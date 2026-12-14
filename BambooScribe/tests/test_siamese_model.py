"""Structural and differential checks against the diagrams and loss in Wang et al."""
import pytest

# The network comparison is optional when using the classical-only dependency set.
torch = pytest.importorskip("torch")
from bambooscribe.siamese_model import InvertedResidualSE, WangSiameseEncoder, contrastive_loss


def test_published_stage_shapes_and_shared_encoder():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = WangSiameseEncoder().eval()
    assert sum(isinstance(m, InvertedResidualSE) for m in net.modules()) == 15
    assert all(p.requires_grad for p in net.parameters())
    sample = torch.randn(2,3,224,224)
    sizes = []
    handles = [stage.register_forward_hook(lambda m,i,o: sizes.append(tuple(o.shape[1:])))
               for stage in net.stages]
    with torch.inference_mode():
        together = net(sample)
        for hook in handles:
            hook.remove()
        separate = torch.cat([net(image[None]) for image in sample])
    assert sizes == [(16,112,112),(24,56,56),(40,28,28),(80,14,14),(112,14,14),(160,7,7)]
    assert net.tail[0].out_channels == 960 and net.fc.in_features == 960
    assert together.shape == (2,10)
    torch.testing.assert_close(separate, together, rtol=1e-4, atol=1e-5)


def test_contrastive_equation_and_gradient():
    a = torch.tensor([[0., 0.], [0., 0.], [0., 0.], [0., 0.]], requires_grad=True)
    b = torch.tensor([[.3, .4], [.1, 0.], [1., 0.], [0., 0.]])
    y = torch.tensor([1, 0, 0, 1])
    loss = contrastive_loss(a,b,y)
    assert loss.item() == pytest.approx(0.5*(.5**2+.5**2)/4)
    loss.backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad[1,0] > 0
    torch.testing.assert_close(a.grad[2:],torch.zeros(2,2))
    torch.testing.assert_close(contrastive_loss(b,a.detach(),y),loss.detach())


def test_training_step_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(101)
    torch.set_num_threads(2)
    net = WangSiameseEncoder().train()
    x = torch.randn(4,3,64,64)
    opt = torch.optim.Adam(net.parameters(),lr=1e-3)
    values = net(x)
    loss = contrastive_loss(values[:2], values[2:], torch.tensor([1,0]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    opt.step()
    target = tmp_path/'checkpoint.pt'
    torch.save(net.state_dict(),target)
    other = WangSiameseEncoder().eval()
    other.load_state_dict(torch.load(target,weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(net.eval()(x),other(x))
