import unittest

from fix_extractor import build_param_groups, freeze_backbone, set_train_mode


class FakeParam:
    def __init__(self):
        self.requires_grad = True

    def requires_grad_(self, flag):
        self.requires_grad = flag
        return self


class FakeModule:
    def __init__(self, n_params=2):
        self._params = [FakeParam() for _ in range(n_params)]
        self.training = True

    def parameters(self):
        return iter(self._params)

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)


class FixExtractorTests(unittest.TestCase):
    def test_freeze_backbone_disables_grads_and_sets_eval(self):
        model = FakeModule()

        freeze_backbone(model)

        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertFalse(model.training)

    def test_param_groups_exclude_backbone_when_fixed(self):
        model, head = FakeModule(3), FakeModule(2)

        groups = build_param_groups(model, head, backbone_lr=0.1, fix_extractor=True)

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]['params'], list(head.parameters()))

    def test_param_groups_keep_backbone_first_when_finetuning(self):
        model, head = FakeModule(3), FakeModule(2)

        groups = build_param_groups(model, head, backbone_lr=0.1, fix_extractor=False)

        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]['params'], list(model.parameters()))
        self.assertEqual(groups[0]['lr'], 0.1)
        self.assertEqual(groups[1]['params'], list(head.parameters()))

    def test_set_train_mode_keeps_fixed_backbone_in_eval(self):
        model, head = FakeModule(), FakeModule()
        head.eval()

        set_train_mode(model, head, fix_extractor=True)

        self.assertFalse(model.training)
        self.assertTrue(head.training)

    def test_set_train_mode_trains_backbone_when_finetuning(self):
        model, head = FakeModule(), FakeModule()
        model.eval()
        head.eval()

        set_train_mode(model, head, fix_extractor=False)

        self.assertTrue(model.training)
        self.assertTrue(head.training)


if __name__ == '__main__':
    unittest.main()
