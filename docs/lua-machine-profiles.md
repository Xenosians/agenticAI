# Lua machine profiles

A machine profile is the one reviewed Lua file that declares where this
deployment connects: its directory, router, ticketing, mailbox lab and model
endpoints, plus any reviewed protocol plugin files. Images and code carry no
destination, account or model path. Moving the application to another machine
means mounting that machine's profile and its separate secret store; every
inbound and outbound link follows them.

The profile is the same script the [adapter runtime](lua-adapters.md) runs at
every boundary, selected and pinned the same way:

- `ITSM_LUA_ADAPTER_FILE`: absolute path of the profile (not a symlink);
- `ITSM_LUA_ADAPTER_SHA256`: its SHA-256. A changed or unreadable file refuses
  every boundary rather than falling back to Python or to environment values;
- `ITSM_LINK_SECRETS_FILE`: absolute path of the private credential store
  described below. Optional; without it the process receives no credentials.

## Shape

```lua
return {
  links = {
    directory = {host = "dc.example.org", port = 636, tls = true,
                 base_dn = "DC=example,DC=org",
                 account_container = "OU=Staff,DC=example,DC=org",
                 email_domain = "example.org",
                 groups = {vpn = "CN=VPN Users,OU=Groups,DC=example,DC=org"},
                 read = {user = "svc-read", secret = "ldap_read"},
                 write = {user = "svc-write", secret = "ldap_write"}},
    router = {url = "https://192.0.2.1", user = "auditor", secret = "router", verify_tls = true},
    proxmox = {url = "https://192.0.2.10:8006", token_id = "janus-reader@pve!operations",
               secret = "proxmox", verify_tls = true, ca_file = "trust/pve-root-ca.pem",
               server_name = "pve.example.org"},
    jira = {url = "https://example.atlassian.net", email = "bot@example.org", secret = "jira"},
    atlassian = {org_id = "org-id", jira_resource = "ari:cloud:jira::site/id", secret = "atlassian"},
    mailbox = {enabled = true, domain = "lab.example.org", smtp_port = 587, imap_port = 993},
    models = {hub = "hub-main",
              profiles = {["hub-main"] = {backend = "transformers", model_path = "models/hub"}},
              allowed_origins = {"https://api.anthropic.com"},
              insecure_http_origins = {}},
  },
  plugins = {
    ["model.harness"] = {file = "plugins/my_harness.lua", sha256 = "<lowercase sha256>"},
  },
  adapt = function(event) return event end,  -- optional; runs at every boundary
}
```

Every key is optional. A script that returns only a function declares no links
and keeps the packaged plugins. The host refuses, rather than ignores, an
unknown section, an unknown key in a section, a misspelled model-profile field
and a malformed host, port, origin or name.

| Section | Keys | Settings it controls |
| --- | --- | --- |
| `directory` | `host`, `port`, `tls`, `ca_file`, `server_name`, `base_dn`, `account_container`, `email_domain`, `groups`, `read`, `write` | LDAP directory backend, its certificate check and its read and write bind accounts |
| `router` | `url`, `user`, `secret`, `verify_tls`, `allow_loopback_http` | OpenWrt base URL and account |
| `proxmox` | `url`, `token_id`, `secret`, `verify_tls`, `ca_file`, `server_name` | Proxmox VE reads: cluster, nodes, guests, storage and tasks |
| `jira` | `url`, `email`, `secret` | Jira ticketing backend |
| `atlassian` | `org_id`, `jira_resource`, `secret` | Atlassian organization administration |
| `mailbox` | `enabled`, `domain`, `smtp_port`, `imap_port` | Lab mailbox provisioning |
| `models` | `hub`, `profiles`, `allowed_origins`, `insecure_http_origins` | Hub model, local model profiles and the outbound model origins |
| `sources` | `allowed_origins`, `insecure_http_origins`, `private_networks`, `user_sites` | What the knowledge crawler may read and where it may connect (see below) |
| `automation` | `enabled`, `lab_subnet`, `ci`, `scans`, `yields`, `every_days` | The machine owner's own lab automation: CI and scans on lab VMs (see below); off unless declared |
| `guests` | `subnet`, `gateway`, `vnet`, `pool`, `image_storage`, `disk_storage`, `template_storage`, `vm_hosts`, `database_hosts`, `nameservers` | Where this deployment's profile VMs and database guests are placed (see below); off unless declared |

A declared section replaces every setting it controls, including ones it leaves
out, which take their defaults. A stale host or credential left in the
environment or `.env` therefore never reaches a connection. Sections the profile
does not declare keep their existing configuration. Explicit constructor
arguments still win.

Relative model paths, and the directory's and Proxmox's `ca_file` (the CA that
signed their certificates), resolve beside the profile. `server_name` is the
name on the certificate when the host is an address: the directory uses it for
LDAP TLS, and Proxmox uses it as the TLS server name (SNI) while keeping full
verification against `ca_file`. `allowed_origins` lists exact
`scheme://host[:port]` origins; plain HTTP is allowed only for an origin listed
in both `allowed_origins` and `insecure_http_origins`.

## Knowledge sources

`sources` decides what the knowledge crawler may read on this machine (Data &
automation → **Crawl a site**). It is separate from `models`: a crawlable site
never becomes a model endpoint, and a model endpoint is never crawled. A machine
that declares no `sources` can crawl nothing.

```lua
sources = {
  allowed_origins = {"https://docs.example.org"},   -- offered to every user
  user_sites = true,                                -- users may add their own sites
  private_networks = {"10.20.0.0/16", "192.168.8.0/24"},  -- intranet ranges a crawl may reach
},
```

- `allowed_origins` lists sites every user may crawl, with the same exact-origin
  and plain-HTTP rules as `models` (`insecure_http_origins`).
- With `user_sites = true`, each user registers their own sites once, in the
  browser (Data & automation → Crawl a site → **Add site**). A registered site is
  kept for that user only and its address is encrypted at rest (Fernet, with the
  extension store's key; a keyed digest names the entry). Up to 50 per user.
- `private_networks` names, in CIDR form, the private address ranges a crawl may
  connect to, such as an intranet wiki's subnet. Ranges are checked when the
  profile loads: never a public range, `0.0.0.0/0`, link-local
  (`169.254.0.0/16`, cloud metadata) or multicast. Without it, crawls reach the
  public internet only.

Where a crawl connects is checked on every connection, on the address the name
resolves to at that moment, and the connection then uses exactly that checked
address. Public internet addresses are reachable over HTTPS; any other address
only inside `private_networks`. A name whose DNS points, or is rebound, at
loopback, a private network the machine did not name, a link-local or cloud
metadata address is refused (`crawl_site_unreachable`) and nothing is read. A
user's plain `http://` site is accepted only when the machine names private
networks, and it then reaches only those. Registering a site never widens where
a crawl may connect, so one profile line per network replaces per-site editing.

A crawl reads one site: it stays on the starting origin and beneath the starting
path, honours the site's `robots.txt` (including `Crawl-delay`, capped at 10 s)
and robots meta tags, follows a redirect only when its target passes the same
checks as a link (at most three hops), reads only HTML, Markdown and plain text,
stores identical pages once, and stops at 25 pages, depth 3, 1.5 MB
of text or 110 seconds, keeping the pages read so far. A `robots.txt` that is
missing allows crawling; one that cannot be read (server error or no connection)
stops the crawl, as RFC 9309 directs. Every request crosses the Lua connection
boundary like any other outbound link. The result is admitted like an uploaded
file (licence, review confirmation, secret and personal-data scan, versions) for
retrieval only: crawled third-party text is never training data. A page the scan
would refuse is withheld and counted rather than blocking the site. The dataset
records each page's address and SHA-256.

## Guest placement

`guests` is where this deployment's new guests are placed: the profile VMs
(`proxmox_vm_create`) and the database guests (`proxmox_database_create`). No
subnet, gateway, VNet, pool, storage or address range is written in product code
(FR-106); a deployment declares its own and the approval shows the exact values.
Without the block, both creation tools refuse and nothing is sent.

```lua
guests = {
  subnet = "10.20.0.0/24",          -- one private IPv4 /24
  gateway = "10.20.0.1",            -- inside the subnet
  vnet = "labnet",                  -- the Proxmox SDN VNet
  pool = "lab",                     -- the Proxmox pool new guests join
  image_storage = "local",          -- isos and import content
  disk_storage = "local-lvm",       -- VM disks and cloud-init
  template_storage = "local",       -- OCI templates for database guests
  vm_hosts = {100, 149},            -- host numbers for profile VMs
  database_hosts = {20, 99},        -- host numbers for database guests
  nameservers = {"1.1.1.1", "9.9.9.9"},
},
```

- Both host ranges are low-high pairs of host numbers inside the subnet, never
  overlapping, the gateway or the network/broadcast address.
- The VNet is a Proxmox SDN VNet id (2-8 lowercase letters and digits); pool and
  storage names follow Proxmox's naming.
- One to three IPv4 nameservers are handed to cloud-init; never the host's own.
- The host refuses the whole block for a public or non-/24 subnet, a gateway
  outside it, a malformed VNet, pool or storage, reversed or overlapping ranges,
  a range that contains the gateway, or an unusable nameserver. A malformed block
  never places half a guest somewhere.

## Operator automation

`automation` is the machine owner's own lab automation, and nobody else's: the
full test suites of every new commit on the owner's repositories, run on a lab
VM, and scheduled non-destructive scans of the owner's lab VMs from a Kali VM.
It is off unless the profile declares the block with `enabled = true`; a
machine without it runs no CI, no scan and stops no VM for room, even when the
VMs' SSH keys exist on it. No VM, address or repository is written in code.

```lua
automation = {
  enabled = true,
  lab_subnet = "10.20.0.0/24",            -- every address below lies inside it
  ci = {vmid = 102, host = "10.20.0.101", user = "ubuntu",
        repositories = {ai = "owner/agenticAI", backend = "owner/agenticBackend",
                        frontend = "owner/agenticFrontend"}},
  scans = {kali_vmid = 104, kali_host = "10.20.0.103", user = "kali",
           targets = {{vmid = 101, address = "10.20.0.100"},
                      {vmid = 102, address = "10.20.0.101"}}},
  yields = {101},                         -- lab VMs that may stop to make room
  every_days = 7,                         -- optional: how often the lab VMs run
},
```

- `ci` names the VM the suites run on and, per suite (`ai`, `backend`,
  `frontend`), the public GitHub repository whose `main` it tests. A commit is
  fetched by its exact hash; nothing is pushed or deployed.
- `scans` names the Kali VM and the scan targets. The scan is one fixed
  non-destructive nmap profile, at a capped rate, against one declared target
  at a time; Kali never scans itself.
- `yields` names the lab VMs Janus may stop when a lease needs their room, and
  starts again after.
- `every_days` runs that work once in so many days: one CI pass for the newest
  commits and one round of scans over every target. Without it CI looks for new
  commits hourly and one target is scanned every 8 hours. When the node has no
  room nothing starts, and the pass is tried again after the usual interval.
- Each part is optional. The host refuses the whole block, and the automation
  stays off, for a VM id that is not a Proxmox id, an address outside
  `lab_subnet` (or its network or broadcast address), a public or IPv6
  `lab_subnet`, a repository that is not `owner/name`, a suite Janus does not
  have, a target listed twice, Kali among its own targets, an `every_days` that
  is not a whole number from 1 to 31, or an unknown key.

Every lease, run and scan goes into the automation ledger, which the owner can
read, pause and undo; the VMs keep every limit of the lab leases (lab VMs only,
at most two running, stopped afterwards).

## Credentials

A credential is never written into Lua. A key named `secret` holds the name of
an entry in the private JSON object at `ITSM_LINK_SECRETS_FILE`:

```json
{"ldap_read": "...", "ldap_write": "...", "router": "...", "proxmox": "...", "jira": "...", "atlassian": "..."}
```

Only the host process reads that file, after Lua has returned its declarations.
The file must be a regular file (not a symlink), readable only by its owner
(no group or other permission bits), at most 64 KB, with at most 64 entries of
lowercase names. A missing entry, a duplicate name or a malformed file refuses
the configuration; the host never connects with a missing credential. A process
started without the variable, such as the trainer, receives the declared links
without any credentials.

## Protocol plugins

`plugins` selects reviewed Lua files for the named protocol codecs listed in
[Lua plugins](lua-plugins.md). Each entry names a `.lua` file beneath the
profile's directory and its SHA-256; the host rechecks the bytes at dispatch and
never falls back to the packaged file when a selected one is invalid.

## Checking a profile

`services.lua_adapters.profile.settings_values()` returns the settings a profile
defines, with credentials resolved, `process_policy()` the outbound model
origins, `automation_policy()` the operator automation (or `None`: off) and
`guest_policy()` where guests are placed (or `None`: creation off). All four
refuse with `lua_adapter_configuration_invalid` instead of returning partial
values. The tests in `tests/unit/services/test_lua_profile.py`,
`tests/unit/services/test_lua_profile_automation.py` and
`tests/unit/services/test_lua_profile_guests.py` show accepted and refused
profiles.
