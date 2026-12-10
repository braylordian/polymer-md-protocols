import numpy as np
import pytest

from polymd.build import build_melt, write_lammps_data


def min_image(d, L):
    return d - L * np.round(d / L)


def test_counts_and_box():
    melt = build_melt(n_chains=12, chain_length=8, density=0.85, seed=3)
    assert melt.n_atoms == 96
    assert len(melt.bonds) == 12 * 7
    assert melt.box_length == pytest.approx((96 / 0.85) ** (1 / 3))


def test_bond_lengths_are_fixed():
    melt = build_melt(20, 15, bond_length=0.97, seed=7)
    u = melt.unwrapped()
    a, b = melt.bonds[:, 0] - 1, melt.bonds[:, 1] - 1
    lengths = np.linalg.norm(u[b] - u[a], axis=1)
    np.testing.assert_allclose(lengths, 0.97, atol=1e-9)
    # Same answer from wrapped coordinates with the minimum-image rule.
    wrapped = np.linalg.norm(min_image(melt.positions[b] - melt.positions[a], melt.box_length), axis=1)
    np.testing.assert_allclose(wrapped, 0.97, atol=1e-6)


def test_positions_inside_box_and_images_consistent():
    melt = build_melt(30, 10, seed=11)
    assert np.all(melt.positions >= 0) and np.all(melt.positions < melt.box_length)
    np.testing.assert_allclose(melt.positions + melt.images * melt.box_length, melt.unwrapped())


def test_no_backfolding():
    melt = build_melt(10, 50, min_backfold=1.02, seed=5)
    u = melt.unwrapped()
    for c in range(10):
        chain = u[c * 50:(c + 1) * 50]
        d = np.linalg.norm(chain[2:] - chain[:-2], axis=1)
        assert d.min() >= 1.02 - 1e-12


def test_bonds_stay_within_chains():
    melt = build_melt(5, 6, seed=2)
    mol = melt.molecule
    assert np.all(mol[melt.bonds[:, 0] - 1] == mol[melt.bonds[:, 1] - 1])


def test_seed_is_reproducible():
    a = build_melt(4, 10, seed=42)
    b = build_melt(4, 10, seed=42)
    np.testing.assert_array_equal(a.positions, b.positions)


def test_bad_arguments():
    with pytest.raises(ValueError):
        build_melt(0, 10)
    with pytest.raises(ValueError):
        build_melt(5, 1)
    with pytest.raises(ValueError):
        build_melt(5, 10, density=0)


def test_data_file_layout(tmp_path):
    melt = build_melt(3, 4, seed=1)
    path = tmp_path / "melt.data"
    write_lammps_data(melt, str(path))
    text = path.read_text().splitlines()
    assert "12 atoms" in text and "9 bonds" in text
    atoms = text.index("Atoms # bond")
    bonds = text.index("Bonds")
    atom_lines = [l for l in text[atoms + 1:bonds] if l.strip()]
    bond_lines = [l for l in text[bonds + 1:] if l.strip()]
    assert len(atom_lines) == 12 and len(bond_lines) == 9
    assert len(atom_lines[0].split()) == 9  # id mol type x y z ix iy iz
