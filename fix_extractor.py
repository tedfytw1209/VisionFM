"""Fixed (frozen) feature-extractor support for the VisionFM classification runners.

With ``--fix_extractor`` the pretrained VisionFM backbone is frozen
(``requires_grad=False``, kept in eval mode so dropout / drop-path stay off)
and only the ClsHead is optimized. Without it, behaviour is unchanged: the
backbone is fine-tuned at its own (lower) learning rate.
"""


def add_fix_extractor_arg(parser):
    parser.add_argument(
        '--fix_extractor', action='store_true', default=False,
        help='Freeze the pretrained VisionFM backbone (fixed feature extractor) '
             'and train only the classification head.')
    return parser


def freeze_backbone(model):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def build_param_groups(model, classifier, backbone_lr, fix_extractor):
    """Optimizer param groups. The backbone group (if any) stays first so the
    logged ``param_groups[0]['lr']`` keeps its meaning when fine-tuning."""
    head_group = {'params': list(classifier.parameters())}
    if fix_extractor:
        return [head_group]
    return [{'params': list(model.parameters()), 'lr': backbone_lr}, head_group]


def set_train_mode(model, classifier, fix_extractor):
    classifier.train()
    if fix_extractor:
        model.eval()
    else:
        model.train()
