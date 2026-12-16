#!/usr/bin/env python3
"""Controlled CQ_PAIR component ablations and six-task full/baseline runs.

Reuses the original native train_epoch, three weighted CEs, MMPareto, encoders
and HealNet. New structural ablations are trained from scratch. Existing ANM
CQ_PAIR checkpoints are read-only references. No OOF cache is required.

no_anchor removes all three 64D anchor-relative response-input blocks, keeping
sender features, ordered pair codes, response MLPs and hard top2 routing.
mri_to_protein keeps only the residual received by the protein branch.
protein_to_mri keeps only the residual received by the MRI branch.
Both directional controls retain both response networks as registered parameters;
the disabled network receives no loss gradient. This does NOT match active
parameter counts or useful computation, and is not claimed to do so.

Only trusted self-created PyTorch checkpoints should be supplied.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('baseline', 'full', 'uniform', 'no_anchor', 'mri_to_protein', 'protein_to_mri')
TASKS = {'ANM': 3, 'ANM_early': 3, 'ANM_MMSE': 5,
         'ADNI': 3, 'ADNI_early': 3, 'ADNI_MMSE': 4}
NATIVE_FILES = ('models.py', 'train.py', 'eval.py', 'data_utils.py', 'ANMdataloder.py',
                'ADNIdataloder.py', 'MRImodels.py', 'Plasmamodels.py', 'healnet.py',
                'min_norm_solvers.py', 'losses.py')
METRICS = ('macro_f1', 'accuracy', 'macro_precision', 'macro_recall', 'auroc', 'aupr')

class ClassQueryCommunication(nn.Module):
    def __init__(self, classes=3, dim=64, mode='pair', momentum=0.9):
        super().__init__()
        if classes < 2 or mode not in ('pair', 'generic', 'no_anchor', 'mri_to_protein', 'protein_to_mri'):
            raise ValueError('Invalid number of classes or communication mode')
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
        if self.mode == 'no_anchor':
            # Remove all three anchor-relative blocks; preserve input width/MLPs.
            zero = torch.zeros_like(feature)
            context = torch.cat((feature, zero, zero, zero, codes), -1)
        else:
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
        if self.mode == 'mri_to_protein':
            to_mri = torch.zeros_like(to_mri)
        elif self.mode == 'protein_to_mri':
            to_protein = torch.zeros_like(to_protein)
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
            match = re.fullmatch(r'cappm_cq_ablation_(full|uniform|no_anchor|mri_to_protein|protein_to_mri)', args.model)
            if match is None or not args.use_healnet:
                raise ValueError('Use this ablation runner; HealNet is required')
            super().__init__(args, input_dim)
            # Preserve the baseline constructor RNG stream for shuffling/dropout.
            # New layers are initialized on CPU before model.to(device).
            with torch.random.fork_rng(devices=[]):
                self.class_query = ClassQueryCommunication(self.head_audio.out_features,
                                                           mode={'full': 'pair', 'uniform': 'generic'}.get(match.group(1), match.group(1)))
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


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding='utf-8')


def model_id(variant):
    return 'model' if variant == 'baseline' else 'cappm_cq_ablation_' + variant


def classifier_for(native, variant):
    return native if variant == 'baseline' else build_model_class(native)


def checkpoint_path(root, task, run, seed):
    return root / 'cappm' / task / run / f'{task}_MMPareto_healnet_{seed}.pth'


def validate_checkpoint(path, task, variant, fingerprint, counts, require_complete=False):
    if not path.is_file():
        raise FileNotFoundError('Missing checkpoint: ' + str(path))
    saved = torch.load(path, map_location='cpu', weights_only=False)
    config = saved.get('args', {})
    allowed = {model_id(variant)}
    if variant == 'full' and task == 'ANM':
        allowed.add('cappm_class_query_pair')  # Read the ORIGINAL CQ_PAIR.
    if (saved.get('task') != task or saved.get('train_fingerprint') != fingerprint
            or config.get('dataset') != task or config.get('model') not in allowed
            or not config.get('use_healnet') or not config.get('use_conflict')):
        raise ValueError('Checkpoint task/split/model contract mismatch: ' + str(path))
    for key, expected in [('batch_size', 16), ('optimizer', 'adam'),
                          ('lr_schedule', 'constant')]:
        if config.get(key) != expected:
            raise ValueError(f'Checkpoint training contract mismatch: {key}: {path}')
    for key, expected in [('learning_rate', 1e-4), ('gamma', .95)]:
        if not np.isclose(config.get(key, float('nan')), expected, rtol=0, atol=1e-12):
            raise ValueError(f'Checkpoint training contract mismatch: {key}: {path}')
    epoch = int(saved['saved_epoch'])
    if epoch < 0 or epoch >= int(config.get('epochs', -1)):
        raise ValueError('Invalid checkpoint epoch: ' + str(path))
    if variant != 'baseline':
        state = {k.removeprefix('module.'): v for k, v in saved['model'].items()}
        expected = torch.tensor(counts * (epoch + 1), dtype=torch.long).expand(2, -1)
        if not torch.equal(state.get('class_query.seen', torch.empty(0)), expected):
            raise ValueError('Anchor counts do not match training data/epoch: ' + str(path))
    if 'preprocessing' not in saved:
        raise ValueError('Checkpoint lacks train-fitted preprocessing: ' + str(path))
    if require_complete and path.parent.name.startswith('CQABL_'):
        match = re.search(r'_(\d+)\.pth$', path.name)
        receipt = path.parent / f'CQABL_seed{match.group(1)}_complete.json'
        if not receipt.is_file():
            raise ValueError('No completed-training receipt; a saved best checkpoint can come from '
                             'an interrupted run: ' + str(path))
        completed = json.loads(receipt.read_text(encoding='utf-8'))
        if completed.get('completed_epochs') != 50 or completed.get('sha256') != digest(path):
            raise ValueError('Completed-training receipt does not match this checkpoint: ' + str(path))
    return saved


def check_communication(device):
    """Real Torch tests; no real patient data is needed here."""
    for classes in (3, 4, 5):
        seed_everything(17)
        base = ClassQueryCommunication(classes=classes).to(device)
        heads = [nn.Linear(64, classes).to(device) for _ in range(2)]
        a = torch.randn(4, 64, device=device, requires_grad=True)
        p = torch.randn(4, 64, device=device, requires_grad=True)
        qa, qp = heads[0](a), heads[1](p)
        initial = base(a, p, qa, qp, *heads)
        assert torch.equal(initial[0], a) and torch.equal(initial[1], p)
        assert len(base.pairs) == classes * (classes - 1)
        for net in (base.to_mri, base.to_protein):
            nn.init.normal_(net[-1].weight, std=.02)
        both = base(a, p, qa, qp, *heads)
        for variant in VARIANTS[1:]:
            trial = copy.deepcopy(base)
            trial.mode = {'full': 'pair', 'uniform': 'generic'}.get(variant, variant)
            assert sum(x.numel() for x in trial.parameters()) == sum(x.numel() for x in base.parameters())
            result = trial(a, p, qa, qp, *heads)
            if variant == 'mri_to_protein':
                assert torch.equal(result[0], a) and torch.equal(result[1], both[1])
            elif variant == 'protein_to_mri':
                assert torch.equal(result[0], both[0]) and torch.equal(result[1], p)
            elif variant == 'no_anchor':
                anchors = trial.anchors(0, heads[0])
                first = trial.responses(a, anchors, trial.to_protein)
                second = trial.responses(a, torch.randn_like(anchors), trial.to_protein)
                assert torch.equal(first, second), 'Anchor-free responses still depend on anchors'
            elif variant == 'uniform':
                first = trial.choose(trial.responses(p, trial.anchors(1, heads[1]), trial.to_mri), qa)[0]
                second = trial.choose(trial.responses(p, trial.anchors(1, heads[1]), trial.to_mri), qa.flip(-1))[0]
                assert torch.equal(first, second)
            else:
                assert all(torch.equal(x, y) for x, y in zip(result, both))
        base.train()
        labels = torch.tensor([0, 1, 2, 0], device=device)
        base.observe_training_batch(a, p, labels)
        assert base.seen.sum().item() == 8
        base.eval()
        before = {k: v.clone() for k, v in base.state_dict().items()}
        assert all(torch.equal(x, y) for x, y in zip(base(a, p, qa, qp, *heads), base(a, p, qa, qp, *heads)))
        assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())
    assert sum(x.numel() for x in ClassQueryCommunication().parameters()) == 43032
    print('COMMUNICATION CHECK PASSED: 3/4/5 classes, identity init, correct directions, '
          'anchor removal, uniform routing, parameter counts, frozen eval.', flush=True)


def verify_original_module(root, device):
    """Check exact 3-class communication against the retained original source."""
    path = root / 'cappm_class_query.py'
    if not path.is_file():
        raise FileNotFoundError('Keep the original source for the parity check: ' + str(path))
    spec = importlib.util.spec_from_file_location('_retained_cq_source', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    seed_everything(13)
    old = original.ClassQueryCommunication().to(device)
    new = ClassQueryCommunication().to(device)
    for net in (old.to_mri, old.to_protein):
        nn.init.normal_(net[-1].weight, std=.02)
    new.load_state_dict(old.state_dict(), strict=True)
    heads = [nn.Linear(64, 3).to(device) for _ in range(2)]
    a, p = (torch.randn(5, 64, device=device) for _ in range(2))
    qa, qp = heads[0](a), heads[1](p)
    for mode in ('pair', 'generic'):
        old.mode = new.mode = mode
        x, y = old(a, p, qa, qp, *heads), new(a, p, qa, qp, *heads)
        assert all(torch.equal(u, v) for u, v in zip(x, y)), 'Original communication forward changed'
        ga = torch.autograd.grad(sum(z.square().sum() for z in x), list(old.parameters()))
        gb = torch.autograd.grad(sum(z.square().sum() for z in y), list(new.parameters()))
        assert all(torch.equal(u, v) for u, v in zip(ga, gb)), 'Original communication gradients changed'
    print('ORIGINAL PARITY PASSED: full/uniform communication outputs and gradients.', flush=True)
    return original


def check_project(args, native, dataset_class, base, device, original):
    """One real native MMPareto optimizer step for EVERY requested variant."""
    import train as training
    from torch.utils.data import DataLoader
    data = dataset_class(split='train', datapath=base)
    loader = DataLoader(data, batch_size=2, shuffle=False, num_workers=0)
    sample = next(iter(loader))
    classes = TASKS[args.dataset]
    for variant in args.variants:
        config = SimpleNamespace(dataset=args.dataset, use_healnet=True,
            model=model_id(variant), ckpt_path='CQABL_CHECK', n_classes=classes,
            use_conflict=True, gamma=.95, clip_grad=False)
        seed_everything(args.seeds[0])
        baseline = native(config, data.get_csvshape()).to(device)
        rng = torch.get_rng_state().clone()
        seed_everything(args.seeds[0])
        model = classifier_for(native, variant)(config, data.get_csvshape()).to(device)
        assert torch.equal(rng, torch.get_rng_state()), 'Constructor RNG changed'
        assert all(torch.equal(model.state_dict()[k], v) for k, v in baseline.state_dict().items())
        baseline.eval()
        model.eval()
        inputs = [value.to(device) for value in sample[:2]]
        with torch.no_grad():
            expected, actual = baseline(*inputs)[0], model(*inputs)[0]
            assert torch.equal(expected, actual), 'Identity initialization changed baseline output'
        del baseline
        if variant == 'full' and args.dataset == 'ANM':
            old_config = copy.copy(config)
            old_config.model = 'cappm_class_query_pair'
            old_model = original.build_model_class(native)(old_config, data.get_csvshape()).to(device)
            for net in (model.class_query.to_mri, model.class_query.to_protein):
                nn.init.normal_(net[-1].weight, std=.02)
            old_model.load_state_dict(model.state_dict(), strict=True)
            old_model.eval()
            with torch.no_grad():
                assert all(torch.equal(x, y) for x, y in zip(model(*inputs), old_model(*inputs)))
            del old_model
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 30, .1)
        training_loader = loader if variant == 'baseline' else PrototypeTrainingLoader(loader, model)
        # One actual native training step, not a surrogate summed-loss check.
        class OneBatch:
            def __len__(self): return 1
            def __iter__(self):
                # Exhausting the wrapped generator runs the post-step anchor update.
                if variant == 'baseline':
                    yield sample
                else:
                    wrapped = PrototypeTrainingLoader([sample], model)
                    yield from wrapped
        del training_loader
        training.train_epoch(config, 0, model, device, OneBatch(), optimizer, scheduler,
                             torch.ones(classes, device=device), None)
        if any(not torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()):
            raise ValueError('Nonfinite parameters/buffers after native step')
        if variant != 'baseline':
            counts = torch.bincount(sample[2], minlength=classes).expand(2, -1)
            assert torch.equal(model.class_query.seen.cpu(), counts)
            for name in ('to_mri', 'to_protein'):
                grad = getattr(model.class_query, name)[-1].weight.grad
                disabled = ((variant == 'mri_to_protein' and name == 'to_mri') or
                            (variant == 'protein_to_mri' and name == 'to_protein'))
                if disabled:
                    assert grad is None or not grad.abs().sum().item()
                else:
                    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum().item() > 0
        model.eval()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            first, second = model(*inputs), model(*inputs)
        assert all(tuple(x.shape) == (2, classes) for x in first[:3])
        assert all(torch.equal(x, y) for x, y in zip(first, second))
        assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
        print(f'CHECK PASSED variant={variant}; native MMPareto step, gradients, '
              f'anchor counts, frozen eval; parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)
        del model, optimizer
        if device.type == 'cuda': torch.cuda.empty_cache()


def evaluate(args, root, run, variant, seed, native, dataset_class, fingerprint, counts, record):
    import pandas as pd
    from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
    from torch.utils.data import DataLoader
    from data_utils import TrainPreprocessor
    path = checkpoint_path(root, args.dataset, run, seed)
    saved = validate_checkpoint(path, args.dataset, variant, fingerprint, counts, require_complete=True)
    if int(saved['args']['epochs']) != 50:
        raise ValueError('Evaluation requires a 50-epoch training contract; smoke runs are checks only')
    seed_everything(seed)
    config = SimpleNamespace(**{**saved['args'], 'model': model_id(variant)})
    data = dataset_class(split=args.split, datapath=root / 'processed_data' / args.dataset / 'overlap',
                         preprocessor=TrainPreprocessor(state=saved['preprocessing']))
    model = classifier_for(native, variant)(config, data.get_csvshape()).to(args.device)
    state = {k.removeprefix('module.'): v for k, v in saved['model'].items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    parameter_count = sum(p.numel() for p in model.parameters())
    frozen = {k: v.detach().clone() for k, v in model.named_buffers()}
    logits, labels, queries = [], [], []
    with torch.inference_mode():
        for a, p, y in DataLoader(data, batch_size=16, shuffle=False, num_workers=args.num_workers):
            out = model(a.to(args.device).float(), p.to(args.device).float())[0]
            logits.append(out.cpu())
            labels.append(y)
            if variant != 'baseline':
                queries.append(torch.stack(model.class_query.last_queries, dim=1).cpu())
    if not all(torch.equal(frozen[k], v) for k, v in model.named_buffers()):
        raise RuntimeError('Inference changed BN or anchor buffers')
    z, y = torch.cat(logits), torch.cat(labels).numpy()
    probabilities = z.softmax(-1).numpy()
    prediction = probabilities.argmax(-1)
    classes = TASKS[args.dataset]
    if set(y) != set(range(classes)):
        raise ValueError('Evaluation split lacks classes; macro AUROC would not be comparable')
    report = classification_report(y, prediction, labels=list(range(classes)), output_dict=True, zero_division=0)
    row = {'task': args.dataset, 'variant': variant, 'run_name': run, 'seed': seed,
        'saved_epoch': int(saved['saved_epoch']), 'parameters': parameter_count,
        'macro_f1': report['macro avg']['f1-score'], 'accuracy': float((prediction == y).mean()),
        'macro_precision': report['macro avg']['precision'], 'macro_recall': report['macro avg']['recall'],
        'auroc': float(roc_auc_score(np.eye(classes)[y], probabilities, average='macro', multi_class='ovr')),
        'aupr': float(average_precision_score(np.eye(classes)[y], probabilities, average='macro'))}
    for c in range(classes):
        for field in ('precision', 'recall', 'f1-score'):
            row[f'class{c}_{field.replace("-", "_")}'] = report[str(c)][field]
    if args.split == 'val' and not np.isclose(row['macro_f1'], saved['f1'], atol=1e-6, rtol=0):
        raise ValueError('Saved validation F1 did not reproduce: ' + str(path))
    frame = pd.DataFrame({'sample_id': data.ids, 'true_label': y, 'prediction': prediction})
    for c in range(classes):
        frame[f'p{c}'] = probabilities[:, c]
    if queries:
        q = torch.cat(queries).numpy()
        for m, name in enumerate(('mri', 'protein')):
            for j in range(2): frame[f'{name}_query{j+1}'] = q[:, m, j]
    frame.to_csv(record / f'{run}_seed{seed}_{args.split}_predictions.csv', index=False)
    write_json(record / f'{run}_seed{seed}_report.json', report)
    print(f'{run} seed={seed}: F1={row["macro_f1"]:.6f}, acc={row["accuracy"]:.6f}', flush=True)
    del model, saved
    if args.device == 'cuda': torch.cuda.empty_cache()
    return row


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['unit', 'check', 'smoke', 'train', 'eval'], required=True)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--dataset', choices=TASKS, default='ANM')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS,
                        default=['no_anchor', 'mri_to_protein', 'protein_to_mri'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--run-name', help='Single variant only; training outputs must start CQABL_')
    parser.add_argument('--reference-run', help='Existing full model; defaults to CQ_PAIR for ANM')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error('Seeds and variants must be unique')
    if args.run_name and len(args.variants) != 1:
        parser.error('--run-name requires one variant')
    for name in (args.run_name, args.reference_run):
        if name and not re.fullmatch(r'[A-Za-z0-9_-]+', name): parser.error('Invalid run name')
    if args.stage in ('train', 'smoke') and args.run_name and not args.run_name.startswith('CQABL_'):
        parser.error('New run names must start CQABL_ to preserve existing experiments')
    if args.device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('Use exactly one visible GPU: CUDA_VISIBLE_DEVICES=0')
    device = torch.device(args.device)
    if args.stage == 'unit':
        check_communication(device)
        return
    root = args.project_root.resolve()
    native_dir = root / 'cappm'
    for name in NATIVE_FILES:
        if not (native_dir / name).is_file(): raise FileNotFoundError(str(native_dir / name))
    sys.path.insert(0, str(native_dir))
    from models import AVClassifier
    from ANMdataloder import ANM
    from ADNIdataloder import ADNI
    from data_utils import TASK_CLASSES
    import train as native_train
    import pandas as pd
    if TASK_CLASSES != TASKS: raise ValueError('Native six-task/class contract differs')
    dataset_class = ADNI if args.dataset.startswith('ADNI') else ANM
    base = root / 'processed_data' / args.dataset / 'overlap'
    if not (base / 'manifest.json').is_file(): raise FileNotFoundError('Missing split manifest: ' + str(base))
    manifest = json.loads((base / 'manifest.json').read_text())
    if manifest.get('split_level') != 'subject':
        raise ValueError('Require an explicitly subject-level split manifest')
    train_data = dataset_class(split='train', datapath=base)
    validation = dataset_class(split='val', datapath=base, preprocessor=train_data.preprocessor)
    train_subjects = {s.rsplit('_', 1)[0] for s in train_data.ids}
    val_subjects = {s.rsplit('_', 1)[0] for s in validation.ids}
    if train_subjects & val_subjects: raise ValueError('Train/val subject overlap')
    fingerprint = train_data.fingerprint
    counts = np.bincount(train_data.get_true_label(), minlength=TASKS[args.dataset])
    if len(counts) != TASKS[args.dataset] or not counts.min(): raise ValueError('Invalid training class counts')
    if args.stage == 'check':
        check_communication(device)
        original = verify_original_module(root, device)
        check_project(args, AVClassifier, dataset_class, base, device, original)
        print('ALL REQUESTED CHECKS PASSED; no checkpoints written.', flush=True)
        return
    runs = {variant: args.run_name or f'CQABL_{args.dataset}_{variant}' +
            ('_SMOKE' if args.stage == 'smoke' else '') for variant in args.variants}
    reference = args.reference_run or ('CQ_PAIR' if args.dataset == 'ANM' else f'CQABL_{args.dataset}_full')
    if args.stage in ('train', 'smoke'):
        # Preflight ALL targets before any model is trained.
        for variant, name in runs.items():
            for seed in args.seeds:
                target = checkpoint_path(root, args.dataset, name, seed)
                if target.exists(): raise FileExistsError('Preserving existing weights: ' + str(target))
    else:
        for variant, name in runs.items():
            for seed in args.seeds:
                validate_checkpoint(checkpoint_path(root, args.dataset, name, seed), args.dataset,
                                    variant, fingerprint, counts, require_complete=True)
        ref_exists = [checkpoint_path(root, args.dataset, reference, s).is_file() for s in args.seeds]
        if any(ref_exists) and not all(ref_exists):
            raise ValueError('Full reference is missing some requested seeds; use the same seed subset')
        if not all(ref_exists):
            print('Full reference unavailable: reporting candidate metrics without claiming a delta.', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    record = root / 'agent_runs' / 'CQ_CORE_ABLATION' / args.dataset / (args.stage + '_' + stamp)
    record.mkdir(parents=True, exist_ok=False)
    protected_paths = [native_dir / name for name in NATIVE_FILES]
    if (root / 'cappm_class_query.py').is_file(): protected_paths.append(root / 'cappm_class_query.py')
    protected_paths += [p for p in base.iterdir() if p.is_file()]
    for run_name in {reference, 'CQ_PAIR', 'CAPPM_subject_split'}:
        for seed in args.seeds:
            path = checkpoint_path(root, args.dataset, run_name, seed)
            if path.is_file(): protected_paths.append(path)
    protected = {str(path): digest(path) for path in protected_paths}
    write_json(record / 'manifest.json', {'task': args.dataset, 'classes': TASKS[args.dataset],
        'stage': args.stage, 'variants': args.variants, 'runs': runs, 'seeds': args.seeds,
        'split': args.split if args.stage == 'eval' else 'train/val',
        'reference_run': reference, 'train_fingerprint': fingerprint,
        'train_rows': len(train_data), 'train_subjects': len(train_subjects),
        'val_rows': len(validation), 'val_subjects': len(val_subjects),
        'class_counts': counts.tolist(), 'epochs': 2 if args.stage == 'smoke' else 50,
        'batch_size': 16, 'optimizer': 'adam', 'learning_rate': 1e-4,
        'gamma': .95, 'lr_schedule': 'constant', 'selection': 'best validation macro-F1; first on ties',
        'prototype_update': 'original train-only post-step EMA 0.9; anchors frozen during evaluation',
        'parameter_control': 'registered shapes matched within each task; disabled networks are inactive',
        'no_anchor': 'zero all three anchor-relative context blocks; retain feature and pair code',
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'script_sha256': digest(Path(__file__)), 'protected_sha256': protected})
    source = record / 'source'
    source.mkdir()
    shutil.copy2(Path(__file__), source / Path(__file__).name)
    for name in NATIVE_FILES: shutil.copy2(native_dir / name, source / name)
    if (root / 'cappm_class_query.py').is_file():
        shutil.copy2(root / 'cappm_class_query.py', source / 'cappm_class_query.py')
    status = record / 'status.json'
    write_json(status, {'status': 'running'})
    previous_cwd = Path.cwd()
    previous_argv = sys.argv[:]
    raw_epoch = native_train.train_epoch
    raw_classifier = native_train.AVClassifier
    try:
        if args.stage in ('train', 'smoke'):
            os.chdir(native_dir)
            for variant, name in runs.items():
                native_train.train_epoch = raw_epoch
                native_train.AVClassifier = classifier_for(AVClassifier, variant)
                if variant != 'baseline': attach_training_adapter(native_train)
                sys.argv = ['train.py', '--dataset', args.dataset, '--model', model_id(variant),
                    '--data_root', str(root / 'processed_data'), '--ckpt_path', name,
                    '--epochs', '2' if args.stage == 'smoke' else '50', '--batch_size', '16',
                    '--optimizer', 'adam', '--learning_rate', '.0001', '--gamma', '.95',
                    '--lr_schedule', 'constant', '--use_conflict', '--use_healnet', '--train',
                    '--seeds', *map(str, args.seeds), '--device', args.device,
                    '--num_workers', str(args.num_workers)]
                for seed in args.seeds:
                    print(f'\nABLATION TRAIN task={args.dataset} variant={variant} seed={seed} run={name}', flush=True)
                    native_train.main(seed)
                    path = checkpoint_path(root, args.dataset, name, seed)
                    validate_checkpoint(path, args.dataset, variant, fingerprint, counts)
                    completed = {'completed_epochs': 2 if args.stage == 'smoke' else 50,
                                 'checkpoint': str(path), 'sha256': digest(path)}
                    write_json(record / f'{name}_seed{seed}_completed.json', completed)
                    write_json(path.parent / f'CQABL_seed{seed}_complete.json', completed)
        else:
            rows = []
            evaluated = set()
            for variant, name in runs.items():
                for seed in args.seeds:
                    rows.append(evaluate(args, root, name, variant, seed, AVClassifier,
                                         dataset_class, fingerprint, counts, record))
                    evaluated.add((name, seed))
            if all(checkpoint_path(root, args.dataset, reference, s).is_file() for s in args.seeds):
                for seed in args.seeds:
                    if (reference, seed) not in evaluated:
                        rows.append(evaluate(args, root, reference, 'full', seed, AVClassifier,
                                             dataset_class, fingerprint, counts, record))
            table = pd.DataFrame(rows)
            table.to_csv(record / f'{args.split}_metrics.csv', index=False)
            fields = list(METRICS) + [c for c in table.columns if c.startswith('class')]
            means = table.groupby(['task', 'run_name', 'variant'])[fields].mean()
            stds = table.groupby(['task', 'run_name', 'variant'])[fields].std(ddof=0)
            means.to_csv(record / 'means.csv')
            stds.to_csv(record / 'std_ddof0.csv')
            print('\nMean metrics:\n' + means.to_string(), flush=True)
            print('\nStd (ddof=0):\n' + stds.to_string(), flush=True)
            refs = table[table.run_name == reference]
            paired = []
            if len(refs):
                for _, row in table[table.run_name != reference].iterrows():
                    ref = refs[refs.seed == row.seed].iloc[0]
                    paired.append({'task': args.dataset, 'run_name': row.run_name, 'seed': int(row.seed),
                        **{f'{field}_delta': float(row[field] - ref[field]) for field in fields}})
                if paired:
                    comparison = pd.DataFrame(paired)
                    comparison.to_csv(record / 'paired_vs_full.csv', index=False)
                    print('\nPaired mean differences vs ' + reference + ':\n' +
                          comparison.groupby('run_name').mean(numeric_only=True).drop(columns='seed').to_string(), flush=True)
        for path, before in protected.items():
            if not Path(path).is_file() or digest(path) != before:
                raise RuntimeError('A protected source/data/reference file changed: ' + path)
        write_json(status, {'status': 'completed', 'protected_files_unchanged': True})
    except Exception as error:
        write_json(status, {'status': 'failed', 'error': str(error)})
        raise
    finally:
        native_train.train_epoch = raw_epoch
        native_train.AVClassifier = raw_classifier
        sys.argv = previous_argv
        os.chdir(previous_cwd)
    print('ORIGINAL SOURCES, DATA AND AVAILABLE REFERENCE CHECKPOINTS PRESERVED', flush=True)
    print('Run record:', record, flush=True)
    archive = shutil.make_archive(str(record), 'zip', root_dir=record)
    print('Archive:', archive, flush=True)
    print('ABLATION COMPLETE', flush=True)


if __name__ == '__main__':
    run()


