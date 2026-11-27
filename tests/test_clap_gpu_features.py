# AuRobust: tests for the torch log-mel path of CLAP
# Prepared by Olcay Palta
"""The torch log-mel path of CLAPZeroShot must reproduce the Hugging Face CLAP extractor."""
import numpy as np
import pytest

transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")


@pytest.mark.slow
@pytest.mark.parametrize("model_id", ["laion/clap-htsat-unfused", "laion/clap-htsat-fused"])
def test_torch_features_match_reference(model_id):
    from aurobust.models import CLAPZeroShot
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        m = CLAPZeroShot(model_id, device=dev)
    except OSError:
        pytest.skip("model not available offline")
    rng = np.random.default_rng(0)
    waves = [0.1 * rng.standard_normal(int(48000 * d)).astype(np.float32) for d in (5.0, 5.0, 3.2, 1.0)]
    np.random.seed(1)
    ref = m.processor.feature_extractor(waves, sampling_rate=48000, return_tensors="pt")
    m.gpu_features = True
    np.random.seed(1)
    out = m._features_hf(waves)  # raw path: keeps the Hugging Face random is_longer flag
    a, b = ref["input_features"].float(), out["input_features"].cpu().float()
    assert a.shape == b.shape
    assert torch.max(torch.abs(a - b)).item() < 1e-3
    assert torch.equal(ref["is_longer"].bool(), out["is_longer"].cpu().bool())
    # 0.2.0 default is_longer=False: every clip gets the flag False; "random" keeps the HF flag
    assert not m._features(waves)["is_longer"].any()
    m.is_longer = None
    np.random.seed(1)
    assert torch.equal(ref["is_longer"].bool(), m._features(waves)["is_longer"].cpu().bool())
