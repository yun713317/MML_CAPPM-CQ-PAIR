#!/usr/bin/env python3
"""CQ_PAIR class-query communication for the ANM diagnosis task.

Retains MRI/protein encoders, HealNet, original auxiliary outputs and MMPareto.
Each receiver requests its predicted top-two classes; the sender responds using
its feature and training-only EMA class anchors. Two messages are simultaneous.
The generic control averages the same six responses without receiver selection.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ClassQueryCommunication(nn.Module):
    def __init__(self, classes=3, dim=64, mode='pair', momentum=0.9):
        super().__init__()
        if classes != 3 or mode not in ('pair', 'generic'):
            raise ValueError('This experiment supports ANM three-class pair/generic modes')
        self.classes, self.dim, self.mode, self.momentum = classes, dim, mode, momentum
        pairs = torch.tensor([(i, j) for i in range(classes) for j in range(classes) if i != j])
        self.register_buffer('pairs', pairs)
        self.register_buffer('pair_codes', F.one_hot(pairs, classes).float().flatten(1))
        self.register_buffer('prototypes', torch.zeros(2, classes, dim))
        self.register_buffer('seen', torch.zeros(2, classes, dtype=torch.long))
        context_dim = 4 * dim + 2 * classes
        def response_network():
            network = nn.Sequential(nn.LayerNorm(context_dim), nn.Linear(context_dim, 64),
                                    nn.GELU(), nn.Linear(64, dim))
            # Identity initialization preserves the full CAPPM forward initially.
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)
            return network
        self.to_mri = response_network()
        self.to_protein = response_network()
        self.last_queries = None

    def anchors(self, modality, classifier):
        values = F.normalize(self.prototypes[modality].detach().clone(), dim=-1, eps=1e-6)
        fallback = F.normalize(classifier.weight.detach(), dim=-1, eps=1e-6)
        return torch.where(self.seen[modality, :, None] > 0, values, fallback)

    def responses(self, sender, anchors, network):
        batch = sender.shape[0]
        count = len(self.pairs)
        feature = F.normalize(sender, dim=-1, eps=1e-6)[:, None].expand(-1, count, -1)
        first = anchors[self.pairs[:, 0]][None].expand(batch, -1, -1)
        second = anchors[self.pairs[:, 1]][None].expand(batch, -1, -1)
        codes = self.pair_codes[None].expand(batch, -1, -1)
        context = torch.cat((feature, feature-first, feature-second, first-second, codes), -1)
        return network(context)

    def choose(self, responses, receiver_logits):
        # Only predicted class indices enter the query; no labels are accepted.
        query = receiver_logits.detach().topk(2, dim=-1).indices
        selection = (self.pairs[None] == query[:, None]).all(-1).to(responses.dtype)
        if self.mode == 'generic':
            selection = torch.ones_like(selection) / len(self.pairs)
        message = (responses * selection[..., None]).sum(1)
        return message, query

    def forward(self, mri, protein, mri_logits, protein_logits, mri_head, protein_head):
        mri_anchors = self.anchors(0, mri_head)
        protein_anchors = self.anchors(1, protein_head)
        # Both senders use the original, pre-communication states.
        to_mri, query_mri = self.choose(
            self.responses(protein, protein_anchors, self.to_mri), mri_logits)
        to_protein, query_protein = self.choose(
            self.responses(mri, mri_anchors, self.to_protein), protein_logits)
        self.last_queries = (query_mri.detach(), query_protein.detach())
        return mri + to_mri, protein + to_protein

    @torch.no_grad()
    def observe_training_batch(self, mri, protein, labels):
        if not self.training:
            raise RuntimeError('Class anchors may only update in training mode')
        labels_cpu = labels.detach().cpu()
        if labels_cpu.ndim != 1 or len(labels_cpu) != len(mri) or len(protein) != len(mri):
            raise ValueError('Prototype feature/label batch mismatch')
        present = labels_cpu.unique().tolist()
        if any(c < 0 or c >= self.classes for c in present):
            raise ValueError('Class ID outside the ANM task')
        labels = labels_cpu.to(mri.device)
        for modality, features in enumerate((mri, protein)):
            for c in present:
                mask = labels == c
                center = features.detach()[mask].mean(0)
                old = self.prototypes[modality, c]
                update = self.momentum * old + (1-self.momentum) * center
                self.prototypes[modality, c].copy_(torch.where(self.seen[modality, c] > 0, update, center))
                self.seen[modality, c].add_(mask.sum())


def build_model_class(original_class):
    class QueryClassifier(original_class):
        def __init__(self, args, input_dim):
            match = re.fullmatch(r'cappm_class_query_(pair|generic)', args.model)
            if match is None or not args.use_healnet:
                raise ValueError('Launch with cappm_class_query.py; this trial retains HealNet')
            super().__init__(args, input_dim)
            # Preserve the baseline constructor RNG stream for shuffling/dropout.
            # New layers are initialized on CPU before model.to(device).
            with torch.random.fork_rng(devices=[]):
                self.class_query = ClassQueryCommunication(self.head_audio.out_features,
                                                           mode=match.group(1))
            self._training_features = None

        def forward(self, mri, protein):
            a, v = self.audio_net(mri), self.visual_net(protein)
            out_a, out_v = self.head_audio(a), self.head_video(v)
            updated_a, updated_v = self.class_query(a, v, out_a, out_v,
                                                   self.head_audio, self.head_video)
            fused = self.heal_transformer([updated_a[:, None, :], updated_v[:, None, :]])
            self._training_features = (a.detach(), v.detach()) if self.training else None
            # Original independent auxiliary-loss semantics are unchanged.
            return fused, out_a, out_v, a, v
    return QueryClassifier


class PrototypeTrainingLoader:
    """Update anchors after optimizer.step, before the next training batch.

    Labels never enter model.forward. Validation/test never use this adapter.
    A single visible GPU is required because DataParallel replica attributes
    cannot safely serve as the prototype observation source across devices.
    """
    def __init__(self, loader, model):
        self.loader, self.model = loader, model

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            yield batch
            core = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            features = core._training_features
            if features is None:
                raise RuntimeError('Training features unavailable for anchor update')
            core.class_query.observe_training_batch(*features, batch[2])
            core._training_features = None


def attach_training_adapter(original_train):
    original_epoch = original_train.train_epoch
    def train_epoch(args, epoch, model, device, dataloader, optimizer, scheduler,
                    class_weights, writer=None):
        return original_epoch(args, epoch, model, device,
                              PrototypeTrainingLoader(dataloader, model), optimizer,
                              scheduler, class_weights, writer)
    original_train.train_epoch = train_epoch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_core(device):
    """Executable mechanism tests, requiring no project data."""
    seed_everything(17)
    m = ClassQueryCommunication().to(device)
    ha, hp = nn.Linear(64, 3).to(device), nn.Linear(64, 3).to(device)
    a = torch.randn(4, 64, device=device, requires_grad=True)
    p = torch.randn(4, 64, device=device, requires_grad=True)
    qa = torch.tensor([[3., 2., 0.]] * 4, device=device)
    qp = torch.tensor([[0., 3., 2.]] * 4, device=device)
    m.eval()
    first, second = m(a, p, qa, qp, ha, hp)
    assert torch.equal(first, a) and torch.equal(second, p), 'Identity initialization failed'
    assert torch.equal(m.last_queries[0], torch.tensor([[0, 1]] * 4, device=device))
    assert not m.seen.any(), 'Forward unexpectedly updated prototypes'
    # Activate the message output for query-sensitivity/gradient tests only.
    for network in (m.to_mri, m.to_protein):
        nn.init.normal_(network[-1].weight, std=.02)
    changed_query = torch.tensor([[3., 0., 2.]] * 4, device=device)
    x1 = m(a, p, qa, qp, ha, hp)[0]
    x2 = m(a, p, changed_query, qp, ha, hp)[0]
    assert not torch.allclose(x1, x2), 'Pair response ignores receiver query'
    generic = copy.deepcopy(m)
    generic.mode = 'generic'
    g1 = generic(a, p, qa, qp, ha, hp)[0]
    g2 = generic(a, p, changed_query, qp, ha, hp)[0]
    assert torch.equal(g1, g2), 'Generic control depends on receiver selection'
    assert sum(x.numel() for x in m.parameters()) == sum(x.numel() for x in generic.parameters())
    x1.square().mean().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    before = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        m(a, p, qa, qp, ha, hp)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()), 'Eval mutated state'
    m.train()
    m.observe_training_batch(a, p, torch.tensor([0, 1, 2, 0]))
    expected = torch.tensor([[2, 1, 1], [2, 1, 1]], device=device)
    assert torch.equal(m.seen, expected), 'Prototype sample counts are wrong'
    assert torch.allclose(m.prototypes[0, 0], a.detach()[[0, 3]].mean(0))
    restored = ClassQueryCommunication().to(device)
    restored.load_state_dict(m.state_dict(), strict=True)
    assert torch.equal(restored.seen, m.seen)
    print('CORE CHECK PASSED: identity init, predicted class queries, query-sensitive messages, '
          'matched generic control, gradients, train-only anchor updates and checkpoint state.', flush=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['unit', 'check', 'smoke', 'train', 'eval'], required=True)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--message-mode', choices=['pair', 'generic'], default='pair')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--run-name')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be unique')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.device == 'cuda' and torch.cuda.device_count() != 1:
        raise RuntimeError('Use one visible GPU: CUDA_VISIBLE_DEVICES=0 python cappm_class_query.py ...')
    device = torch.device(args.device)
    if args.stage == 'unit':
        check_core(device)
        return
    root = args.project_root.resolve()
    model_dir = root / 'cappm'
    sys.path.insert(0, str(model_dir))
    from ANMdataloder import ANM
    from models import AVClassifier
    import train as original_train
    import eval as original_eval
    base = root / 'processed_data' / 'ANM' / 'overlap'
    if not (base / 'manifest.json').is_file():
        raise FileNotFoundError('ANM split manifest not found: ' + str(base))
    mode = args.message_mode
    model_id = 'cappm_class_query_' + mode
    run_name = args.run_name or ('CQ_' + mode.upper() + ('_SMOKE' if args.stage == 'smoke' else ''))
    if (not re.fullmatch(r'[A-Za-z0-9_-]+', run_name)
            or run_name in ('UMT', 'CAPPM_subject_split', 'CONCAT_CONTROL')):
        parser.error('Choose a new run name distinct from the baseline/control directories')
    classifier = build_model_class(AVClassifier)
    if args.stage == 'check':
        check_core(device)
        seed_everything(args.seeds[0])
        data = ANM(split='train', datapath=base)
        config = SimpleNamespace(dataset='ANM', use_healnet=True, model=model_id, ckpt_path=run_name)
        baseline = AVClassifier(config, data.get_csvshape()).to(device)
        baseline_rng = torch.get_rng_state().clone()
        seed_everything(args.seeds[0])
        model = classifier(config, data.get_csvshape()).to(device)
        if not torch.equal(torch.get_rng_state(), baseline_rng):
            raise RuntimeError('New module changed the baseline constructor RNG stream')
        bstate = baseline.state_dict()
        if not all(torch.equal(model.state_dict()[k], value) for k, value in bstate.items()):
            raise RuntimeError('Baseline parameter/buffer initialization changed')
        mri, protein, label = next(iter(torch.utils.data.DataLoader(data, batch_size=2)))
        mri, protein, label = mri.to(device), protein.to(device), label.to(device)
        baseline.eval()
        model.eval()
        with torch.no_grad():
            expected = baseline(mri, protein)[0]
            actual = model(mri, protein)[0]
            if not torch.equal(expected, actual):
                raise RuntimeError('Identity-initialized model differs from CAPPM forward')
        del baseline
        model.train()
        outputs = model(mri, protein)
        if any(tuple(value.shape) != (2, 3) for value in outputs[:3]):
            raise RuntimeError('Classifier output shape mismatch')
        loss = sum(F.cross_entropy(value, label) for value in outputs[:3])
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                           for p in model.parameters()):
            raise RuntimeError('Non-finite loss/gradients')
        if any(network[-1].weight.grad is None or not network[-1].weight.grad.abs().sum().item()
               for network in (model.class_query.to_mri, model.class_query.to_protein)):
            raise RuntimeError('Message output is disconnected from fusion loss')
        model.class_query.observe_training_batch(*model._training_features, label)
        model._training_features = None
        model.eval()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            first = model(mri, protein)[0]
            second = model(mri, protein)[0]
        if not torch.equal(first, second) or not all(torch.equal(state[k], v) for k,v in model.state_dict().items()):
            raise RuntimeError('Evaluation is not deterministic or mutated model state')
        print('CHECK PASSED: exact baseline initialization/forward, outputs=(2,3), finite loss/gradients, '
              'learnable messages and deterministic frozen-prototype eval; '
              f'parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)
        return
    import pandas as pd
    labels = pd.read_csv(base / 'y_train.csv', dtype={'ID_Visit': str})
    fingerprint = hashlib.sha256(('\n'.join(labels.ID_Visit.tolist()) + '\n' +
        ','.join(map(str, labels.label.tolist()))).encode()).hexdigest()
    checkpoints = [model_dir / 'ANM' / run_name / f'ANM_MMPareto_healnet_{seed}.pth' for seed in args.seeds]
    if args.stage in ('smoke', 'train'):
        for path in checkpoints:
            if path.exists():
                raise FileExistsError('Preserving existing weights: ' + str(path))
    else:
        for path in checkpoints:
            saved = torch.load(path, map_location='cpu', weights_only=False)
            if (saved.get('task') != 'ANM' or saved.get('train_fingerprint') != fingerprint
                    or saved.get('args', {}).get('model') != model_id
                    or not saved['args'].get('use_healnet') or not saved['args'].get('use_conflict')):
                raise ValueError('Checkpoint task/split/variant mismatch: ' + str(path))
            class_counts = np.bincount(labels.label.to_numpy(), minlength=3)
            expected_seen = torch.tensor(class_counts * (int(saved['saved_epoch']) + 1)).expand(2, -1)
            seen_key = 'module.class_query.seen' if 'module.class_query.seen' in saved['model'] else 'class_query.seen'
            if seen_key not in saved['model'] or not torch.equal(saved['model'][seen_key], expected_seen):
                raise ValueError('Prototype observations do not match the training split/epochs: ' + str(path))
            del saved
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    tag = args.stage + ('_' + args.split if args.stage == 'eval' else '')
    record = root / 'agent_runs' / run_name / (tag + '_' + stamp)
    record.mkdir(parents=True, exist_ok=False)
    manifest = {'variant': model_id, 'message_mode': mode, 'stage': args.stage,
        'split': args.split if args.stage == 'eval' else 'train/val', 'seeds': args.seeds,
        'baseline': 'CAPPM_subject_split; HealNet, encoders and independent auxiliary outputs retained',
        'change': 'one simultaneous exchange selected by receiver predicted top-two class pair',
        'prototype_update': 'EMA 0.9 of training-batch embeddings after optimizer step; no eval updates',
        'initialization': 'zero message output; baseline constructor RNG preserved',
        'epochs': 2 if args.stage == 'smoke' else 50, 'batch_size': 16,
        'optimizer': 'adam', 'learning_rate': .0001, 'gamma': .95, 'lr_schedule': 'constant',
        'use_conflict': True, 'use_healnet': True, 'train_fingerprint': fingerprint,
        'split_manifest_sha256': sha256(base / 'manifest.json'), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'device': str(device), 'script_sha256': sha256(Path(__file__).resolve()),
        'source_sha256': {name: sha256(model_dir / name) for name in (
            'models.py', 'train.py', 'eval.py', 'data_utils.py', 'ANMdataloder.py',
            'MRImodels.py', 'Plasmamodels.py', 'healnet.py', 'min_norm_solvers.py')},
        'checkpoints': list(map(str, checkpoints))}
    (record / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    os.chdir(model_dir)
    original_train.AVClassifier = classifier
    original_eval.AVClassifier = classifier
    attach_training_adapter(original_train)
    common = ['--dataset', 'ANM', '--model', model_id, '--data_root', str(root / 'processed_data'),
              '--ckpt_path', run_name, '--use_conflict', '--use_healnet', '--seeds',
              *map(str, args.seeds), '--device', args.device, '--num_workers', str(args.num_workers),
              '--batch_size', '16']
    status_path = record / 'status.json'
    status_path.write_text(json.dumps({'status': 'running'}))
    try:
        print(f'Variant={model_id}; CAPPM + candidate 2 only; output={run_name}', flush=True)
        if args.stage in ('smoke', 'train'):
            sys.argv = ['train.py', *common, '--epochs', '2' if args.stage == 'smoke' else '50',
                        '--optimizer', 'adam', '--learning_rate', '0.0001', '--gamma', '0.95',
                        '--lr_schedule', 'constant', '--train']
            for seed in args.seeds:
                print(f'\nCLASS QUERY RUN seed={seed}', flush=True)
                original_train.main(seed)
        else:
            sys.argv = ['eval.py', *common, '--split', args.split]
            results = []
            for seed in args.seeds:
                report, auc, aupr = original_eval.main(seed)
                results.append({'seed': seed, 'macro_f1': report['macro avg']['f1-score'],
                    'accuracy': report['accuracy'], 'macro_precision': report['macro avg']['precision'],
                    'macro_recall': report['macro avg']['recall'], 'auroc': auc, 'aupr': aupr})
            table = pd.DataFrame(results)
            table.to_csv(record / f'{args.split}_metrics.csv', index=False)
            print(table.to_string(index=False))
            print('Mean:', table.drop(columns='seed').mean().to_dict())
            print('Std (ddof=0):', table.drop(columns='seed').std(ddof=0).to_dict())
            print('Metrics:', record / f'{args.split}_metrics.csv')
            if args.split == 'val':
                comparisons = []
                for result in results:
                    seed = result['seed']
                    own_path = model_dir / 'ANM' / run_name / f'ANM_MMPareto_healnet_{seed}.pth'
                    own = torch.load(own_path, map_location='cpu', weights_only=False)
                    if not np.isclose(own['f1'], result['macro_f1'], atol=1e-6, rtol=0):
                        raise ValueError('Best-validation F1 did not reproduce: ' + str(own_path))
                    del own
                    baseline_path = model_dir / 'ANM' / 'CAPPM_subject_split' / f'ANM_MMPareto_healnet_{seed}.pth'
                    if not baseline_path.is_file():
                        continue
                    baseline = torch.load(baseline_path, map_location='cpu', weights_only=False)
                    if (baseline.get('task') != 'ANM' or baseline.get('train_fingerprint') != fingerprint
                            or not baseline['args'].get('use_conflict') or not baseline['args'].get('use_healnet')
                            or baseline['args'].get('model') != 'model'):
                        raise ValueError('Reference is not the matched CAPPM baseline: ' + str(baseline_path))
                    comparisons.append({'seed': seed, 'baseline_macro_f1': float(baseline['f1']),
                        'candidate_macro_f1': result['macro_f1'],
                        'macro_f1_delta': result['macro_f1'] - float(baseline['f1']),
                        'baseline_accuracy': float(baseline['acc']), 'candidate_accuracy': result['accuracy'],
                        'accuracy_delta': result['accuracy'] - float(baseline['acc'])})
                    del baseline
                if comparisons:
                    paired = pd.DataFrame(comparisons)
                    paired.to_csv(record / 'val_vs_CAPPM.csv', index=False)
                    print('\nPaired validation comparison:')
                    print(paired.to_string(index=False))
                    print('Mean macro-F1 delta:', paired.macro_f1_delta.mean())
                    print('Reference seeds found:', len(paired), '/', len(results))
        status_path.write_text(json.dumps({'status': 'completed'}))
    except Exception as error:
        status_path.write_text(json.dumps({'status': 'failed', 'error': str(error)}, indent=2))
        raise
    print('Run record:', record)


if __name__ == '__main__':
    run()
