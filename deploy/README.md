# Deploying OKrawl

Everything runs on one VPS:

```
okrawl.fun        → the live site (static files served by Caddy)
okrawl.fun/api/*  → the API (Python, read-only on the crawlers' database)
www.okrawl.fun    → redirects to okrawl.fun
```

Caddy obtains and renews the HTTPS certificates itself.

## What to look for in a VPS

- **Virtualisation:** KVM. Avoid OpenVZ; Chromium can have problems there.
- **Resources:** at least 2 vCPU and 4 GB RAM. 4–6 vCPU and 8–12 GB RAM run 4–6 browser workers comfortably.
- **Disk:** NVMe if offered; the crawlers write to SQLite constantly.
- **System:** Ubuntu 24.04 or 22.04, with root and SSH access.

## 1. Domain (DNS)

At your domain provider, delete any existing `A`/`AAAA` records for `@` and `www` (often a parking page), then add:

| Type | Name | Value |
|---|---|---|
| A | `@` (okrawl.fun) | IP address of the VPS |
| A | `www` | IP address of the VPS |

If the VPS also has an IPv6 address, add matching `AAAA` records. Records can take from a few minutes to a few
hours to propagate; check with `dig +short okrawl.fun`.

## 2. Install on the VPS

```bash
ssh root@VPS_IP
apt-get update && apt-get install -y git
git clone https://github.com/okrawl/okrawl /root/okrawl     # or copy the folder with scp
cd /root/okrawl && bash deploy/setup.sh
```

The crawlers start when the script finishes. Once DNS points at the VPS, Caddy fetches the certificates by itself.

To check:

```bash
systemctl status okrawl-crawler okrawl-web caddy
journalctl -u okrawl-crawler -f              # pages being read, live (Ctrl+C to exit)
curl -s https://okrawl.fun/api/stats | head -c 300
```

Open https://okrawl.fun: the indicator at the top should say "N crawlers reading". If it says "Demo data", the page
cannot reach the API: check `systemctl status okrawl-web` and the `curl` command above.

Settings live in `/etc/okrawl.env`: number of browser workers, wait time, contract addresses and an optional LLM key.
After changing them, run `systemctl restart okrawl-crawler okrawl-web`.

**When do the crawlers stop?** When the queue is empty, that is, when every page reachable from the seed sites has
been read. To keep the dataset growing, add new sites to `/opt/okrawl/seeds.txt` and restart the crawlers.

## 3. Updating

```bash
cd /root/okrawl && git pull && bash deploy/setup.sh
```

The script copies the new code to `/opt/okrawl`, keeps `/etc/okrawl.env` and the data in `/var/lib/okrawl`, and
restarts the services.

## 4. After the contracts are deployed

Fill in the contract addresses in two places:

- `/etc/okrawl.env`: `OKRAWL_REGISTRY`, `OKRAWL_DISTRIBUTOR`, `OKRAWL_VERIFIER`, `OKRAWL_OPERATOR_KEY`, `XLAYER_RPC`.
- `web/bots.html`: the `okrawl-chain-id`, `okrawl-rpc`, `okrawl-token`, `okrawl-registry` and `okrawl-distributor`
  meta tags. Until they are set, the "Run a crawler" page runs in a clearly marked demo mode.

## Security notes

- Log in with an SSH key instead of a password, and turn off root password login.
- The setup leaves only ports 22 (SSH), 80 and 443 open in the firewall.
- The API opens the database read-only. The crawlers run as a separate user with limited rights.
- Keys go only in `/etc/okrawl.env`; never share or commit them.
