## Code Style & Conventions

- **Keep It Simple:** Prefer simple, direct solutions. Avoid unnecessary complexity, overengineering, or fancy approaches.
- **No global variables:** Do not use mutable global variables or hard-coded configuration values. Store environment-specific values and secrets in `.env` files, application configuration in an appropriate config file/module, and parameters of functions and methods.
- **Minimize inline comments:** Prefer clear, self-explanatory code over comments. Avoid inline comments unless they explain a non-obvious, exceptional, or otherwise important piece of logic.
- **PEP 8/257 documentation:** All classes, methods, and functions must have appropriate PEP-style (Google style) docstrings describing their purpose and, where useful, their parameters, return values.
- **Type hints:** All function and method parameters must have explicit type hints, and all functions and methods must have an explicit return type annotation. Use precise types rather than overly broad types such as `Any` whenever practical.