# Security

Report a vulnerability through **Security > Report a vulnerability** on GitHub, not in a public issue.

What to know before deploying:

- Admin routes are off until `ATLAS_ADMIN_TOKEN` is set. Search routes are open. There is no rate limiting.
- `atlas mcp --http` has no authentication of its own. Keep it local or behind an authenticated proxy.
- Private columns are found by rules on names and values. Rules can miss one, so read the plan before you build.
- A browser bundle is public. Do not export one from a private catalogue.
- Product texts reach agents and may contain hostile instructions. The server tells agents to treat them as data, which
  lowers the risk but does not remove it.
