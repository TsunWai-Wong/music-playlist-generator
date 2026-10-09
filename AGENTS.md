## Code Style & Conventions

- **Keep It Simple:** Prefer simple, direct solutions. Avoid unnecessary complexity, overengineering, or fancy approaches.
- **No global variables or hard-coded values:** Do not use global variables, and do not hard-code tunable values in code. Marking a module-level name `Final` or writing it in `UPPER_CASE` does not make it acceptable. This covers limits and bounds (for example minimum and maximum song counts, text lengths, list sizes), defaults, thresholds, weights, timeouts, retry counts, URLs, model names, and file paths. Each such value must live in exactly one of these places:
  - **`.env`** (with a placeholder in `.env.example`) for secrets and values that differ between machines or deployments: API keys, URLs, providers, model names.
  - **`config.toml`** (committed) for application tuning that is reviewed with the code and shared by every environment: limits, bounds, defaults, pool sizes. Add the key named after its `Settings` field; never put secrets here.
  - **A parameter** of the function or method that uses it, supplied by its caller.

  `pop_can/config.py` (the `Settings` class) loads both files into one typed object and validates them. A new setting is declared there and listed in exactly one of `.env.example` or `config.toml`. Pass configuration in (hand down `Settings` or the specific values) instead of importing it as a global.
- **Minimize inline comments:** Prefer clear, self-explanatory code over comments. Avoid inline comments unless they explain a non-obvious, exceptional, or otherwise important piece of logic.
- **PEP 8/257 documentation:** All classes, methods, and functions must have appropriate PEP-style (Google style) docstrings describing their purpose and, where useful, their parameters, return values.
- **Type hints:** All function and method parameters must have explicit type hints, and all functions and methods must have an explicit return type annotation. Use precise types rather than overly broad types such as `Any` whenever practical.