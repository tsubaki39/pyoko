import { execFileSync } from "node:child_process";
import { copyFileSync } from "node:fs";
import { join } from "node:path";

process.chdir(import.meta.dirname);
const target = "wasm32-unknown-unknown";
const dir = process.env.CARGO_TARGET_DIR || "../target";
execFileSync("cargo", [
  "build", "--locked", "-p", "pyoko-c", "--profile", "wasm",
  "--target", target, "--target-dir", dir,
], { stdio: "inherit" });
copyFileSync(join(dir, target, "wasm", "pyoko_c.wasm"), "pyoko.wasm");
for (const file of ["README.md", "LICENSE-APACHE", "LICENSE-MIT"]) {
  copyFileSync(join("..", file), file);
}
