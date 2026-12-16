import numpy as np
from PIL import Image
from typer.testing import CliRunner

from siber.cli import app

runner = CliRunner()


def test_cli_full_cycle(tmp_path):
    root = tmp_path / ".siber"
    image_path = tmp_path / "product.png"
    rng = np.random.default_rng(4)
    arr = rng.integers(60, 220, (420, 420, 3), dtype=np.uint8)
    Image.fromarray(arr).save(image_path)

    result = runner.invoke(app, ["init", "--root", str(root)])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["owner", "add", "Toko Uji", "--root", str(root)])
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        app,
        ["asset", "add", str(image_path), "--owner", "Toko Uji", "--root", str(root)],
    )
    assert result.exit_code == 0, result.output
    assert "Aset terdaftar" in result.output

    output_path = tmp_path / "watermarked.png"
    result = runner.invoke(
        app,
        [
            "embed", str(image_path), "--asset", "does-not-exist",
            "--engine", "classic", "-o", str(output_path),
            "--root", str(root),
        ],
    )
    assert result.exit_code != 0  # asset "0" should not exist

    # Retrieve the asset id via the registry directly.
    from siber.config import resolve_paths
    from siber.registry import Registry

    registry = Registry(resolve_paths(root))
    asset = registry.list_assets()[0]
    result = runner.invoke(
        app,
        [
            "embed", str(image_path), "--asset", asset.id[:8],
            "--engine", "classic", "-o", str(output_path),
            "--root", str(root),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output_path.exists()

    result = runner.invoke(
        app, ["extract", str(output_path), "--engine", "classic", "--root", str(root)]
    )
    assert result.exit_code == 0, result.output
