"""Image preprocessing helpers for the CIFAR-10 study.

All image arrays use uint8 RGB with shape (n, height, width, 3).
"""
from __future__ import annotations

import cv2
import hashlib
import numpy as np
from scipy import ndimage
from PIL import Image, ImageEnhance
import pandas as pd

RANDOM_SEED = 42


def phash64(image: np.ndarray) -> int:
    """Compute a 64-bit perceptual hash using the low-frequency 2-D DCT."""
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].reshape(-1)
    median = np.median(low[1:])
    bits = low > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_phashes(images: np.ndarray, progress_every: int = 10_000) -> np.ndarray:
    """Compute hashes for all images; stores only 64-bit integers."""
    hashes = np.empty(len(images), dtype=np.uint64)
    for idx, image in enumerate(images):
        hashes[idx] = phash64(image)
        if progress_every and (idx + 1) % progress_every == 0:
            print(f"Đã tính pHash: {idx + 1:,}/{len(images):,}")
    return hashes


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return int(int(hash_a) ^ int(hash_b)).bit_count()


def exact_duplicate_groups(images: np.ndarray) -> list[list[int]]:
    """Return groups of byte-identical images using a SHA-256 pixel digest.

    A perceptual-hash collision does not prove two images are identical. Therefore
    pHash matches are reported separately and only genuinely identical pixel
    arrays are eligible for automatic removal.
    """
    buckets: dict[bytes, list[int]] = {}
    for idx, image in enumerate(images):
        contiguous = np.ascontiguousarray(image)
        digest = hashlib.sha256(contiguous.tobytes()).digest()
        buckets.setdefault(digest, []).append(idx)
    return [indices for indices in buckets.values() if len(indices) > 1]


def phash_collision_groups(hashes: np.ndarray) -> list[list[int]]:
    """Return groups sharing the same 64-bit pHash (candidate matches only)."""
    buckets: dict[int, list[int]] = {}
    for idx, value in enumerate(hashes):
        buckets.setdefault(int(value), []).append(idx)
    return [indices for indices in buckets.values() if len(indices) > 1]


def near_duplicate_pairs(
    hashes: np.ndarray,
    max_images: int = 5_000,
    max_hamming: int = 2,
    random_state: int = RANDOM_SEED,
) -> list[tuple[int, int, int]]:
    """Find near-duplicate candidates within a deterministic subset.

    Hamming distance is measured on the 64-bit pHash. The subset cap avoids the
    quadratic memory cost of comparing all 50,000 CIFAR-10 training images at once.
    Exact pixel-identical copies are separately verified on the full training split.
    """
    from sklearn.neighbors import NearestNeighbors

    n = min(len(hashes), max_images)
    rng = np.random.default_rng(random_state)
    chosen = np.sort(rng.choice(len(hashes), size=n, replace=False)) if len(hashes) > n else np.arange(n)
    binary = np.zeros((n, 64), dtype=np.uint8)
    for row, original_idx in enumerate(chosen):
        value = int(hashes[original_idx])
        binary[row] = [(value >> bit) & 1 for bit in range(63, -1, -1)]

    nn = NearestNeighbors(metric="hamming", algorithm="brute", n_jobs=-1, radius=max_hamming / 64)
    nn.fit(binary)
    neighborhoods = nn.radius_neighbors(return_distance=False)
    pairs = []
    for local_i, neighbors in enumerate(neighborhoods):
        for local_j in neighbors:
            if local_j <= local_i:
                continue
            dist = int(np.count_nonzero(binary[local_i] != binary[local_j]))
            if 0 < dist <= max_hamming:
                pairs.append((int(chosen[local_i]), int(chosen[local_j]), dist))
    return pairs


def remove_exact_duplicate_indices(groups: list[list[int]]) -> list[int]:
    """Keep the first member of each exact-hash group; return indices to remove."""
    remove = []
    for group in groups:
        remove.extend(group[1:])
    return sorted(set(remove))


def resize_and_reconstruct(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize to target_size then return to original 32x32 for fair metric comparison."""
    interpolation = cv2.INTER_AREA if target_size < image.shape[0] else cv2.INTER_CUBIC
    resized = cv2.resize(image, (target_size, target_size), interpolation=interpolation)
    back = cv2.resize(resized, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
    return back


def augment_image(image: np.ndarray, method: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply one deterministic-by-seed augmentation and return uint8 RGB."""
    rng = rng or np.random.default_rng(RANDOM_SEED)
    image = np.asarray(image, dtype=np.uint8)
    if method == "horizontal_flip":
        output = np.fliplr(image)
    elif method == "vertical_flip":
        output = np.flipud(image)
    elif method == "rotate_15":
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)
        output = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    elif method == "random_crop":
        h, w = image.shape[:2]
        pad = 4
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        top = int(rng.integers(0, 2 * pad + 1))
        left = int(rng.integers(0, 2 * pad + 1))
        output = cv2.resize(padded[top:top + h, left:left + w], (w, h), interpolation=cv2.INTER_AREA)
    elif method == "gaussian_noise":
        noise = rng.normal(0, 10, size=image.shape)
        output = np.clip(image.astype(np.float32) + noise, 0, 255)
    elif method == "brightness_contrast":
        output = ImageEnhance.Contrast(Image.fromarray(image)).enhance(1.2)
        output = ImageEnhance.Brightness(output).enhance(1.1)
        output = np.asarray(output)
    else:
        raise ValueError(f"Augmentation không hỗ trợ: {method}")
    return np.ascontiguousarray(np.clip(output, 0, 255).astype(np.uint8))


def convert_color_space(images: np.ndarray, color_space: str) -> np.ndarray:
    """Convert RGB batch to RGB, grayscale, HSV or CIELAB arrays."""
    if color_space == "RGB":
        return images.copy()
    outputs = []
    for image in images:
        if color_space == "Grayscale":
            converted = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None]
        elif color_space == "HSV":
            converted = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        elif color_space == "LAB":
            converted = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        else:
            raise ValueError(f"Không gian màu không hỗ trợ: {color_space}")
        outputs.append(converted)
    return np.stack(outputs)


def normalize_color_space(images: np.ndarray, color_space: str) -> np.ndarray:
    """Convert uint8 OpenCV color-space output to float32 with channel-aware scales.

    RGB/Grayscale use [0, 1]. OpenCV uint8 HSV uses H in [0, 179] and S/V
    in [0, 255], so each channel is scaled by its own valid range. OpenCV uint8
    CIELAB stores L in [0, 255] and a/b around 128; a/b are centered and scaled
    to approximately [-1, 1].
    """
    arr = np.asarray(images)
    converted = convert_color_space(arr, color_space)
    out = converted.astype(np.float32, copy=False)
    if color_space in {"RGB", "Grayscale"}:
        return out / 255.0
    if color_space == "HSV":
        out[..., 0] /= 179.0
        out[..., 1:] /= 255.0
        return out
    if color_space == "LAB":
        out[..., 0] /= 255.0
        out[..., 1] = (out[..., 1] - 128.0) / 127.0
        out[..., 2] = (out[..., 2] - 128.0) / 127.0
        return out
    raise ValueError(f"Không gian màu không hỗ trợ: {color_space}")


def permutation_test_same_class_pairs(
    labels_a: np.ndarray,
    pairs: np.ndarray,
    labels_b: np.ndarray | None = None,
    n_permutations: int = 2_000,
    random_state: int = RANDOM_SEED,
) -> dict[str, float | int]:
    """Permutation test for same-class enrichment among a fixed candidate-edge set.

    ``pairs`` has shape (n_pairs, 2). If ``labels_b`` is omitted, both endpoints
    index ``labels_a`` (within-split pairs). Otherwise the first endpoint indexes
    ``labels_a`` and the second indexes ``labels_b`` (cross-split pairs).

    Labels are permuted independently within each split, preserving each split's
    observed class counts. This avoids the invalid independence assumption behind
    raising the marginal same-class probability to the number of overlapping pairs.
    The one-sided alternative is enrichment of same-class candidate pairs.
    """
    y_a = np.asarray(labels_a)
    y_b = y_a if labels_b is None else np.asarray(labels_b)
    edge = np.asarray(pairs, dtype=np.int64)
    if edge.size == 0:
        return {
            "n_pairs": 0, "observed_same_class": 0, "observed_same_class_share": float("nan"),
            "null_mean_same_class": float("nan"), "permutation_p_value": float("nan"),
        }
    if edge.ndim != 2 or edge.shape[1] != 2:
        raise ValueError("pairs phải có shape (n_pairs, 2).")
    if edge[:, 0].min() < 0 or edge[:, 0].max() >= len(y_a):
        raise IndexError("Chỉ số đầu mút thứ nhất nằm ngoài labels_a.")
    if edge[:, 1].min() < 0 or edge[:, 1].max() >= len(y_b):
        raise IndexError("Chỉ số đầu mút thứ hai nằm ngoài labels_b.")

    observed = int(np.sum(y_a[edge[:, 0]] == y_b[edge[:, 1]]))
    rng = np.random.default_rng(random_state)
    null_counts = np.empty(n_permutations, dtype=np.int32)
    for iteration in range(n_permutations):
        perm_a = rng.permutation(y_a)
        perm_b = perm_a if labels_b is None else rng.permutation(y_b)
        null_counts[iteration] = np.sum(perm_a[edge[:, 0]] == perm_b[edge[:, 1]])
    p_value = (1 + int(np.sum(null_counts >= observed))) / (n_permutations + 1)
    return {
        "n_pairs": int(len(edge)),
        "observed_same_class": observed,
        "observed_same_class_share": float(observed / len(edge)),
        "null_mean_same_class": float(null_counts.mean()),
        "null_sd_same_class": float(null_counts.std(ddof=1)) if n_permutations > 1 else 0.0,
        "permutation_p_value": float(p_value),
    }


def _otsu_edges(magnitude: np.ndarray) -> np.ndarray:
    """Nhị phân hóa bản đồ độ lớn gradient bằng ngưỡng Otsu của CHÍNH ảnh đó.

    Magnitude được chuẩn hóa về 0–255 cho từng ảnh rồi lấy ngưỡng Otsu. Tỷ lệ pixel
    cạnh vì vậy phụ thuộc nội dung ảnh, khác với phân vị cố định (sẽ cho tỷ lệ hằng số).
    """
    scaled = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if scaled.max() == 0:
        return np.zeros(scaled.shape, dtype=np.uint8)
    threshold, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (scaled > threshold).astype(np.uint8)


def edge_map(image: np.ndarray, method: str, setting: str) -> np.ndarray:
    """Bản đồ cạnh nhị phân (0/1) cho Sobel, Prewitt hoặc Canny với hai bộ tham số.

    - Sobel: setting A dùng kernel 3×3, setting B dùng kernel 5×5. Ngưỡng Otsu.
    - Prewitt: setting A dùng kernel 3×3, setting B dùng kernel mở rộng 5×3 (làm trơn
      5 hàng, đạo hàm 3 cột) và 3×5 cho trục y. Ngưỡng Otsu.
    - Canny: setting A (50, 150), setting B (100, 200).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if method == "Sobel":
        ksize = 3 if setting == "A" else 5
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
        return _otsu_edges(cv2.magnitude(gx, gy))
    if method == "Prewitt":
        k = 3 if setting == "A" else 5
        d = np.array([-1, 0, 1], dtype=np.float32)
        kx = np.outer(np.ones(k, dtype=np.float32), d)  # (k, 3): làm trơn theo hàng, đạo hàm theo cột
        ky = np.outer(d, np.ones(k, dtype=np.float32))  # (3, k)
        gray32 = gray.astype(np.float32)
        gx = cv2.filter2D(gray32, -1, kx)
        gy = cv2.filter2D(gray32, -1, ky)
        return _otsu_edges(cv2.magnitude(gx, gy))
    if method == "Canny":
        low, high = (50, 150) if setting == "A" else (100, 200)
        return (cv2.Canny(gray, low, high) > 0).astype(np.uint8)
    raise ValueError(f"Edge detector không hỗ trợ: {method}")


def peak_signal_noise_ratio(im1, im2, *, data_range=255.0):
    """PSNR (dB) giữa hai ảnh cùng kích thước; trả về inf nếu hai ảnh giống hệt."""
    a = np.asarray(im1, dtype=np.float64)
    b = np.asarray(im2, dtype=np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / mse))


def _ssim_2d(a, b, data_range, win_size):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    n = win_size ** 2
    cov_norm = n / (n - 1.0)  # hiệp phương sai mẫu
    ux = ndimage.uniform_filter(a, win_size)
    uy = ndimage.uniform_filter(b, win_size)
    vx = cov_norm * (ndimage.uniform_filter(a * a, win_size) - ux * ux)
    vy = cov_norm * (ndimage.uniform_filter(b * b, win_size) - uy * uy)
    vxy = cov_norm * (ndimage.uniform_filter(a * b, win_size) - ux * uy)
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
    pad = (win_size - 1) // 2
    return float(s[pad:-pad, pad:-pad].mean())


def structural_similarity(im1, im2, *, channel_axis=None, data_range=255.0, win_size=7):
    """Mean SSIM (cửa sổ đều win_size x win_size, K1=0.01, K2=0.03)."""
    a = np.asarray(im1, dtype=np.float64)
    b = np.asarray(im2, dtype=np.float64)
    if channel_axis is not None:
        a = np.moveaxis(a, channel_axis, -1)
        b = np.moveaxis(b, channel_axis, -1)
        return float(np.mean([_ssim_2d(a[..., c], b[..., c], data_range, win_size)
                              for c in range(a.shape[-1])]))
    return _ssim_2d(a, b, data_range, win_size)


def pixel_saturation_stats(images: np.ndarray, threshold: int = 250, chunk: int = 2_000):
    """Tỷ lệ pixel >= threshold và == 255 theo từng kênh R, G, B.

    Trả về hai mảng shape (3,): (share_>=threshold, share_==255). Xử lý theo lô để
    tránh tạo mảng bool lớn cho toàn bộ tập 50.000 ảnh.
    """
    arr = np.asarray(images)
    ge = np.zeros(3, dtype=np.int64)
    eq = np.zeros(3, dtype=np.int64)
    for start in range(0, len(arr), chunk):
        block = arr[start:start + chunk]
        ge += (block >= threshold).sum(axis=(0, 1, 2))
        eq += (block == 255).sum(axis=(0, 1, 2))
    total = arr.shape[0] * arr.shape[1] * arr.shape[2]
    return ge / total, eq / total


def mean_abs_pixel_diff(im1: np.ndarray, im2: np.ndarray) -> float:
    """Sai khác tuyệt đối trung bình theo pixel và kênh (thang 0–255)."""
    a = np.asarray(im1, dtype=np.int16)
    b = np.asarray(im2, dtype=np.int16)
    return float(np.mean(np.abs(a - b)))


def _popcount64(values: np.ndarray) -> np.ndarray:
    """Số bit 1 của từng phần tử uint64 (vectorized)."""
    values = np.ascontiguousarray(values, dtype=np.uint64)
    if values.size == 0:
        return np.zeros(0, dtype=np.int16)
    bits = np.unpackbits(values.view(np.uint8).reshape(-1, 8), axis=1)
    return bits.sum(axis=1).astype(np.int16)


def hamming_pairs_all(hashes: np.ndarray, max_hamming: int = 2):
    """Tìm MỌI cặp có Hamming <= max_hamming trên toàn bộ hash, không lấy mẫu.

    Nguyên lý chuồng bồ câu: chia 64 bit thành (max_hamming + 1) khối liên tiếp.
    Nếu hai hash khác nhau tối đa max_hamming bit, ít nhất một khối phải bằng nhau.
    Do đó chỉ cần so các cặp cùng giá trị ở một khối (ứng viên), rồi xác minh khoảng
    cách đầy đủ trên 64 bit. Cách này không bỏ sót cặp nào thỏa điều kiện.

    Trả về (DataFrame với cột i, j, hamming gồm cả khoảng cách 0, kích thước nhóm lớn nhất).
    """
    hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
    n = len(hashes)
    n_blocks = max_hamming + 1
    edges = np.linspace(0, 64, n_blocks + 1).round().astype(int)
    lefts, rights = [], []
    max_bucket = 0
    for b in range(n_blocks):
        lo, hi = int(edges[b]), int(edges[b + 1])
        mask = np.uint64((1 << (hi - lo)) - 1)
        keys = (hashes >> np.uint64(lo)) & mask
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        ends = np.r_[starts[1:], len(sorted_keys)]
        for s, e in zip(starts, ends):
            size = int(e - s)
            if size < 2:
                continue
            max_bucket = max(max_bucket, size)
            members = np.sort(order[s:e])
            ii, jj = np.triu_indices(len(members), k=1)
            lefts.append(members[ii])
            rights.append(members[jj])
    columns = ["i", "j", "hamming"]
    if not lefts:
        return pd.DataFrame(columns=columns), max_bucket
    left = np.concatenate(lefts).astype(np.int64)
    right = np.concatenate(rights).astype(np.int64)
    unique_keys = np.unique(left * n + right)
    left, right = unique_keys // n, unique_keys % n
    distances = _popcount64(hashes[left] ^ hashes[right])
    keep = distances <= max_hamming
    result = pd.DataFrame({
        "i": left[keep], "j": right[keep], "hamming": distances[keep].astype(int),
    })
    return result.sort_values(["hamming", "i", "j"]).reset_index(drop=True), max_bucket


def popcount64(values: np.ndarray) -> np.ndarray:
    """Số bit 1 của từng hash uint64 (công khai để notebook kiểm tra cấu trúc hash)."""
    return _popcount64(values)


def hamming_pairs_between(hashes_a: np.ndarray, hashes_b: np.ndarray, max_hamming: int = 2):
    """Mọi cặp (i trong A, j trong B) có Hamming <= max_hamming. Dùng cho kiểm tra train–test.

    Ghép hai tập, chạy hamming_pairs_all, rồi chỉ giữ cặp có một phần tử thuộc mỗi tập.
    Trả về (DataFrame với cột i, j, hamming; i là chỉ số trong A, j là chỉ số trong B).
    """
    a = np.asarray(hashes_a, dtype=np.uint64)
    b = np.asarray(hashes_b, dtype=np.uint64)
    pairs, max_bucket = hamming_pairs_all(np.concatenate([a, b]), max_hamming)
    na = len(a)
    cross = pairs[(pairs["i"] < na) & (pairs["j"] >= na)].copy()
    cross["j"] = cross["j"] - na
    return cross.reset_index(drop=True), max_bucket


def exact_cross_matches(images_a: np.ndarray, images_b: np.ndarray) -> list[tuple[int, int]]:
    """Cặp (i trong A, j trong B) có byte pixel giống hệt nhau, xác nhận bằng SHA-256."""
    index: dict[bytes, list[int]] = {}
    for i, img in enumerate(images_a):
        digest = hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()
        index.setdefault(digest, []).append(i)
    matches = []
    for j, img in enumerate(images_b):
        digest = hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()
        for i in index.get(digest, []):
            matches.append((i, j))
    return matches
