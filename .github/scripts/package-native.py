import argparse
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import wave
import zipfile
from pathlib import Path

TARGETS = {
    "x86_64-unknown-linux-gnu": ("pyoko", "libpyoko_c.so", "libpyoko_c.a"),
    "x86_64-pc-windows-msvc": ("pyoko.exe", "pyoko_c.dll", "pyoko_c.lib"),
    "aarch64-apple-darwin": ("pyoko", "libpyoko_c.dylib", "libpyoko_c.a"),
}


def package(output, files, unpacked):
    if output.suffix == ".zip":
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
        with zipfile.ZipFile(output) as archive:
            archive.extractall(unpacked)
    else:
        with tarfile.open(output, "w:gz") as archive:
            for name, path in files.items():
                archive.add(path, arcname=name)
        with tarfile.open(output) as archive:
            archive.extractall(unpacked, filter="data")


def smoke_cli(executable, scratch):
    audio = scratch / "smoke.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * 4_800))
    subprocess.run([executable, "compile", audio, "smoke.json"], check=True, cwd=scratch)


def smoke_c(sdk, scratch, shared, static, windows):
    source = scratch / "smoke.c"
    source.write_text(
        """#include "pyoko.h"

int main(void) {
    PyokoStatus status = PYOKO_STATUS_INVALID_ARGUMENT;
    Pyoko *engine = pyoko_create(48000, PYOKO_MICRO, PYOKO_BALANCED, &status);
    if (engine == NULL) {
        return 1;
    }
    pyoko_destroy(engine);
    return status == PYOKO_STATUS_OK ? 0 : 1;
}
""",
        encoding="utf-8",
    )
    include = sdk / "include"
    lib = sdk / "lib"
    static_flags = shlex.split((sdk / "native-static-libs.txt").read_text(encoding="utf-8"))
    if windows:
        static_exe = scratch / "smoke-static.exe"
        dynamic_exe = sdk / "bin" / "smoke-dynamic.exe"
        command = ["cl", "/nologo", "/MD", f"/I{include}", source]
        subprocess.run(
            [*command, f"/Fe{static_exe}", lib / static, "/link", *static_flags],
            check=True,
            cwd=scratch,
        )
        subprocess.run(
            [*command, f"/Fe{dynamic_exe}", lib / f"{shared}.lib"], check=True, cwd=scratch
        )
    else:
        static_exe = scratch / "smoke-static"
        dynamic_exe = scratch / "smoke-dynamic"
        command = ["cc", "-I", include, source]
        subprocess.run(
            [*command, lib / static, *static_flags, "-o", static_exe], check=True, cwd=scratch
        )
        subprocess.run(
            [*command, lib / shared, f"-Wl,-rpath,{lib}", "-o", dynamic_exe],
            check=True,
            cwd=scratch,
        )
    subprocess.run([static_exe], check=True, cwd=scratch)
    subprocess.run([dynamic_exe], check=True, cwd=scratch)


def report_runtime(target, binaries):
    for binary in binaries:
        if target.endswith("-linux-gnu"):
            info = subprocess.check_output(["readelf", "--version-info", binary], text=True)
            versions = re.findall(r"\bGLIBC_(\d+(?:\.\d+)+)\b", info)
            version = max(versions, key=lambda value: tuple(map(int, value.split("."))))
            print(f"{binary.name} requires glibc {version} or newer.")
        elif target.endswith("-darwin"):
            subprocess.run(["xcrun", "vtool", "-show-build", binary], check=True)


def main():
    parser = argparse.ArgumentParser(description="Build and verify native release archives.")
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("version")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cli, shared, static = TARGETS[args.target]
    windows = args.target.endswith("-msvc")
    flags = ["--locked", "--release", "--target", args.target]
    cli_flags = flags
    if windows:
        cli_flags = [
            *flags,
            "--config",
            f'target.{args.target}.rustflags = ["-C", "target-feature=+crt-static"]',
        ]
    subprocess.run(
        ["cargo", "build", *cli_flags, "-p", "pyoko", "--features", "offline", "--bin", "pyoko"],
        check=True,
    )
    rustc_flags = ["--print=native-static-libs"]
    if args.target.endswith("-darwin"):
        rustc_flags.extend(["-C", f"link-arg=-Wl,-install_name,@rpath/{shared}"])
    result = subprocess.run(
        ["cargo", "rustc", *flags, "-p", "pyoko-c", "--color", "never", "--", *rustc_flags],
        stderr=subprocess.PIPE,
        text=True,
    )
    print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    native_flags = re.search(r"(?m)^note: native-static-libs: (.+)$", result.stderr)
    if native_flags is None:
        raise RuntimeError("Could not determine the system libraries needed for static linking.")

    build = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / args.target / "release"
    ext = "zip" if windows else "tar.gz"
    suffix = f"{args.version}-{args.target}.{ext}"
    licenses = {name: Path(name) for name in ("LICENSE-APACHE", "LICENSE-MIT")}
    cli_files = {**licenses, cli: build / cli}
    c_files = {
        **licenses,
        "include/pyoko.h": Path("bindings/c/pyoko.h"),
        f"lib/{static}": build / static,
    }
    if windows:
        c_files[f"bin/{shared}"] = build / shared
        c_files[f"lib/{shared}.lib"] = build / f"{shared}.lib"
    else:
        c_files[f"lib/{shared}"] = build / shared

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        dependencies = scratch / "native-static-libs.txt"
        dependencies.write_text(native_flags[1] + "\n", encoding="utf-8")
        c_files[dependencies.name] = dependencies
        unpacked_cli = scratch / "cli"
        sdk = scratch / "sdk"
        package(args.output / f"pyoko-cli-{suffix}", cli_files, unpacked_cli)
        package(args.output / f"pyoko-c-{suffix}", c_files, sdk)
        smoke_cli(unpacked_cli / cli, scratch)
        smoke_c(sdk, scratch, shared, static, windows)
        if not windows:
            report_runtime(args.target, [unpacked_cli / cli, sdk / "lib" / shared])


if __name__ == "__main__":
    main()
