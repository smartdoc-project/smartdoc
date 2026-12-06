import numpy as np

from datasets.generate import HEIGHT, KINDS, PROFILES, WIDTH, degrade, make_page, render_page


def test_pages_render_for_every_kind_and_layout():
    for index, kind in enumerate(KINDS):
        for layout in range(3):
            page, lines = render_page(
                kind, layout, np.random.default_rng([index, layout])
            )
            assert page.size == (WIDTH, HEIGHT) and page.mode == "L"
            assert lines and np.asarray(page).min() < 100


def test_degrade_is_aligned_and_reproducible():
    clean = np.asarray(render_page("letter", 0, np.random.default_rng(0))[0])
    for profile in PROFILES:
        first, params = degrade(clean, profile, np.random.default_rng(1))
        second, _ = degrade(clean, profile, np.random.default_rng(1))
        assert first.shape == clean.shape and first.dtype == np.uint8
        assert np.array_equal(first, second)
        assert 0 <= params["severity"] <= 1
        # Still the same document: the degraded page correlates with the clean one.
        assert np.corrcoef(first.ravel(), clean.ravel())[0, 1] > 0.5


def test_degrade_works_on_small_crops():
    crop = np.full((160, 160), 255, np.uint8)
    crop[60:70, 20:140] = 0
    for profile in PROFILES:
        noisy, _ = degrade(crop, profile, np.random.default_rng(2))
        assert noisy.shape == crop.shape


def test_every_kind_and_profile_is_used(tmp_path):
    for side in ("clean", "noisy"):
        (tmp_path / side).mkdir()
    pairs = set()
    for index in range(len(KINDS) * len(PROFILES)):
        _, record = make_page(([0, 0, index], tmp_path, index, None, None, 128))
        pairs.add((record["kind"], record["profile"]))
    assert len(pairs) == len(KINDS) * len(PROFILES)
