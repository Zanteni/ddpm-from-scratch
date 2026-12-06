"""
Fréchet Inception Distance (FID): measures how close the distribution of
generated images is to real images, by comparing statistics (mean,
covariance) of features extracted from a pretrained InceptionV3 network.
Lower FID = generated images are statistically closer to real ones.

    FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2*sqrt(Sigma_r @ Sigma_g))

InceptionV3 is used as a fixed, pretrained feature extractor rather than
reimplemented from scratch — it's a standard, borrowed tool (like
torchvision's CIFAR10 loader), not something specific to diffusion models.

Note: FID requires a substantial sample size to be numerically stable and
meaningful (typically thousands of images for both real and generated
sets) — with too few samples, the covariance matrices become singular and
the result becomes unreliable.
"""

import numpy as np
from scipy.linalg import sqrtm
import torch
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights


def compute_fid(real_features, fake_features):
    """
    Args:
        real_features, fake_features: (N, D) — feature vectors from a
            pretrained InceptionV3, one row per image
    Returns:
        A single float: the FID score (0 = identical distributions).
    """
    real_features = real_features.double().numpy()
    fake_features = fake_features.double().numpy()

    mean_r = np.mean(real_features, axis=0)
    mean_f = np.mean(fake_features, axis=0)

    cov_r = np.cov(real_features, rowvar=False)
    cov_f = np.cov(fake_features, rowvar=False)

    dist = np.sum((mean_r - mean_f) ** 2)

    # sqrtm can return tiny spurious imaginary components due to floating
    # point precision in its eigendecomposition; the true result should
    # always be real, so we discard the imaginary part explicitly.
    covmean = sqrtm(cov_r @ cov_f).real
    trace_term = np.trace(cov_r + cov_f - 2 * covmean)

    fid = dist + trace_term
    return float(fid)


def load_inception_model(device="cpu"):
    """
    Loads a pretrained InceptionV3, configured to output pooled features
    (2048-dim) rather than classification logits.
    """
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def get_inception_features(images, model):
    """
    Args:
        images: (N, 3, H, W), values in [0, 1], on the same device as model
    Returns:
        (N, 2048) feature tensor, on the CPU
    """
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return model((images - mean) / std).cpu()