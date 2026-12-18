// `bun dev`: the engine API and the Vite dev server together, with hot
// reload for the app. Ctrl+C, or either process exiting, stops both.
// The API restarts only with this script; it does not watch Python files.
// Vite starts once the API answers, so an open tab never reloads into
// proxy errors while the API is still loading torch and the model.
const python = new URL("../../python", import.meta.url).pathname;
const API = "http://127.0.0.1:8765";
const READY_WAIT_MS_MAX = 60_000;
const READY_POLL_MS = 250;

const api = Bun.spawn(["uv", "run", "python", "-m", "py7wonders_ml.tracker_api", "--port", "8765"], {
  cwd: python,
  stdout: "inherit",
  stderr: "inherit",
});
const children: Bun.Subprocess[] = [api];

function stop(code: number): never {
  for (const child of children) child.kill();
  process.exit(code);
}

process.on("SIGINT", () => stop(0));
process.on("SIGTERM", () => stop(0));

/** True once the API answers, false if it exits or the wait runs out first. */
async function apiReady(): Promise<boolean> {
  const deadline = Date.now() + READY_WAIT_MS_MAX;
  while (Date.now() < deadline) {
    if (api.exitCode !== null) return false;
    try {
      const response = await fetch(`${API}/api/models`);
      if (response.ok) return true;
    } catch {
      // Not listening yet.
    }
    await Bun.sleep(READY_POLL_MS);
  }
  return false;
}

if (!(await apiReady())) {
  console.error(api.exitCode !== null ? "the tracker API exited before it was ready" : `the tracker API did not answer within ${READY_WAIT_MS_MAX / 1000} s`);
  stop(api.exitCode ?? 1);
}
children.push(Bun.spawn(["bunx", "vite"], { stdout: "inherit", stderr: "inherit" }));
const first = await Promise.race(children.map((child) => child.exited));
stop(first);
