# Project-scoped environment variables (E: Drive Priority)
$env:RUSTUP_HOME = "E:\DevTools\Rust"
$env:CARGO_HOME = "E:\DevTools\Cargo"
$env:CARGO_TARGET_DIR = "E:\DevTools\BuildCache\Rust"
$env:npm_config_cache = "E:\DevTools\Cache\npm"
$env:PIP_CACHE_DIR = "E:\DevTools\Cache\pip"
$env:AI_MODELS_DIR = "E:\DevTools\AIModels"
if ($env:PATH -notlike "*E:\DevTools\Cargo\bin*") {
    $env:PATH = "E:\DevTools\Cargo\bin;$env:PATH"
}
