# Running the autobot in the cloud (no PC needed)

The bot runs the same way on a small Linux server as on your PC: research around the clock,
paper (or, once you enable it, live) sessions during market hours, the end-of-day review,
and the dashboard. On the server it runs under systemd, which restarts it if it crashes and
starts it again after a reboot.

You do four things: create the server, save its key, test the login, and run one command.
Creating the account and agreeing to its terms is yours to do; everything after that is
scripted.

## 1. Pick a server

| Option | Cost | Machine | Notes |
|---|---|---|---|
| **Oracle Cloud Always Free** | $0, no end date | Up to 4 ARM cores, 24 GB RAM | Card needed to verify identity. Free ARM machines are often "Out of capacity"; upgrading to Pay As You Go fixes that (2a). |
| **Azure for Students** (your A&M email) | Free credits, no card | B2s (2 cores, 4 GB) | Credits run out; set a budget alert. Renew yearly while enrolled. |
| **DigitalOcean via the GitHub Student Developer Pack** | Free credits for about a year | Basic droplet, 2 cores / 4 GB | Apply with your A&M email at education.github.com/pack. |
| Any paid VPS | About $5-25/month | 2+ cores, 4+ GB | Hetzner, DigitalOcean, Linode, etc. |

Minimum: 2 cores, 2 GB RAM (the setup adds swap on small machines). More cores mean more
agents evaluated per hour. Always choose **Ubuntu 24.04**.

## 2. Create the server

### 2a. Oracle: upgrade to Pay As You Go first (so the free ARM machine is actually available)

Free-tier-only accounts are often refused ARM capacity for weeks ("Out of capacity" in
every availability domain). Pay As You Go accounts get it far more reliably, and the Always
Free allowance stays free: one ARM machine up to 4 OCPUs / 24 GB, 200 GB of disk, and its
public IP cost $0. You are billed only for things beyond that, so set a $1 alarm first.

**Step 1: budget alert (do this before upgrading)**
1. Menu ☰ > **Billing & Cost Management** > **Budgets** > **Create budget**.
2. Name `free-tier-guard`, target: your root compartment (`jayrasmuson (root)`),
   schedule: monthly, budget amount: **1** (USD).
3. Budget alert rule: threshold type **Percentage of budget**, **Actual spend**,
   threshold **100**, your email address. **Create**.
   You now get an email the moment anything costs money.

**Step 2: upgrade**
1. Menu ☰ > **Billing & Cost Management** > **Upgrade and manage payment**.
2. **Upgrade to Pay As You Go** (or "Upgrade your account"), confirm the card already on
   file, and submit.
3. Wait for the confirmation email. It can take from a few minutes to a few hours; the
   page shows "upgrade in progress" until then. Create the instance only after it finishes.

**Staying at $0 afterwards:** create only the one instance below, keep it to at most
4 OCPUs / 24 GB on the **VM.Standard.A1.Flex** shape, keep the default boot volume, and do
not add block volumes, load balancers or databases. If the budget email ever arrives,
check Billing > Cost analysis to see what is charging.

### 2b. Oracle: create the instance

Oracle signs you out after a while without activity, and the form is lost. Have this page
open next to it and work through it in one go.

1. (If you have no Oracle account yet: sign up at cloud.oracle.com/free and pick a home
   region near you; it cannot be changed. Then do 2a.)
2. Menu ☰ > **Compute** > **Instances** > **Create instance**. Fill in the form top to bottom:
   - **Name:** `autobot`.
   - **Placement:** leave the availability domain as is (change it only if 2d tells you to).
     Leave fault domain on "let Oracle choose".
   - **Image and shape:**
     - Change image > **Ubuntu** > **Canonical Ubuntu 24.04** (not "Minimal", not Oracle Linux).
     - Change shape > **Virtual machine** > **Ampere** > **VM.Standard.A1.Flex**.
       Set **4 OCPUs and 24 GB** memory (the full free allowance). If it still says out of
       capacity, use 2 OCPUs / 12 GB and resize later.
   - **Security:** leave Shielded instance off.
   - **Networking:** a new account has no network yet, so the form needs two choices here:
     - Primary network: **Create new virtual cloud network** (default name, root compartment).
     - Subnet: **Create new public subnet** (default name and range, e.g. 10.0.0.0/24).
     - Private IPv4: automatically assign.
     - **Automatically assign public IPv4 address: ON.** It stays greyed out until a
       *public* subnet is chosen. If it will not unlock, see 2c.
     - IPv6: off.
   - **Add SSH keys:** **Generate a key pair for me**, then click **Download private key**.
     Oracle never shows it again. (Downloading the public key too is harmless.)
   - **Boot volume:** leave the default.
3. Click **Create**. If you see "Out of capacity", go to 2d. Otherwise wait until the
   instance shows **Running** and copy its **Public IP address** from the instance page.
   The login name is `ubuntu`.

### 2c. If the public IPv4 switch will not unlock

Create the network first, then select it:
1. Menu ☰ > **Networking** > **Virtual cloud networks** > **Start VCN Wizard** >
   **Create VCN with Internet Connectivity** > Start. Name it `autobot-vcn`, keep the
   defaults, then **Next** > **Create**.
2. Back in the instance form, Networking: **Select existing virtual cloud network** >
   `autobot-vcn`, and **Select existing subnet** > **public subnet-autobot-vcn**.
3. Turn **Automatically assign public IPv4 address** ON.

### 2d. "Out of capacity for shape VM.Standard.A1.Flex"

This means Oracle has no free ARM machine available in that spot right now. Your settings
are fine. Try, in order:
1. A smaller size: 1 OCPU / 6 GB (resize up later).
2. Another availability domain under Placement (only some regions have more than one).
3. Again later: capacity frees up during the day, often overnight or early morning.
4. If you have not yet: upgrade to **Pay As You Go** (2a). If you already did and it still
   fails, give it a few hours; the upgrade can take time to take effect.
5. Or use Azure for Students (2e) instead.

### 2e. Azure for Students, step by step

1. Activate at azure.microsoft.com/free/students with your A&M email.
2. Create a resource > **Virtual machine**:
   - Image **Ubuntu Server 24.04 LTS**, size **B2s**.
   - Authentication: **SSH public key**, generate a new key pair, user name `azureuser`.
   - Inbound ports: **SSH (22)** only.
   - Review + create, then **Download private key and create resource**.
3. Copy the public IP. The login name is `azureuser`.
4. Set a budget alert (Cost Management > Budgets) so credits never turn into charges.

## 3. Save the key and test the login (PowerShell)

Windows' SSH refuses a private key that other accounts can read, so move it into your
`.ssh` folder and lock it down. Run these one at a time (for Azure, the file ends in `.pem`;
adjust the name in the second command):

```powershell
New-Item -ItemType Directory -Force $HOME\.ssh | Out-Null
```
```powershell
Move-Item (Get-ChildItem $HOME\Downloads\ssh-key*.key | Where-Object Name -notlike "*.pub" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName $HOME\.ssh\oracle.key
```
```powershell
icacls $HOME\.ssh\oracle.key /inheritance:r /grant:r "$($env:USERNAME):R"
```

Test it (replace the address; type `yes` the first time):

```powershell
ssh -i $HOME\.ssh\oracle.key ubuntu@YOUR.PUBLIC.IP "uname -m; lsb_release -ds; sudo -n true && echo sudo-ok"
```

It should print `aarch64` (Oracle) or `x86_64` (Azure), `Ubuntu 24.04...`, and `sudo-ok`.
Common errors:
- `UNPROTECTED PRIVATE KEY FILE` or `bad permissions`: run the `icacls` line again.
- `Connection timed out`: the instance has no public IP or is not running yet (see 2c).
- `Permission denied (publickey)`: wrong key file or wrong login name (`ubuntu` vs `azureuser`).

## 4. Move the bot to the server

In PowerShell, in the project folder:

```powershell
.\deploy\push_to_server.ps1 -Server ubuntu@YOUR.PUBLIC.IP -Key $HOME\.ssh\oracle.key
```

This:
1. checks it can log in,
2. **stops the bot on this PC and removes its autostart** (only one copy may ever run;
   two copies would both trade once live trading is on),
3. uploads the code and everything the bot has learned (about 150 MB),
4. installs Python and the exact package versions the models were trained with,
5. starts the bot and dashboard as services that survive reboots.

It takes a few minutes the first time. If anything fails, the script says so and tells you
how to restart the bot on this PC.

## 5. Open the dashboard

**From this PC** (encrypted SSH tunnel; the dashboard is never exposed to the internet):

```powershell
.\deploy\open_dashboard.ps1 -Server ubuntu@YOUR.PUBLIC.IP -Key $HOME\.ssh\oracle.key
```

**From your phone:** install Tailscale (free for personal use) on your phone, sign in, then
run the push once more with `-Tailscale`:

```powershell
.\deploy\push_to_server.ps1 -Server ubuntu@YOUR.PUBLIC.IP -Key $HOME\.ssh\oracle.key -CodeOnly -Tailscale
```

The server prints a login link: open it and sign in to the same Tailscale account as your
phone. The script then prints the dashboard address (a private 100.x.y.z address that only
your devices can reach) and a password.

## Everyday commands

```powershell
# update the code on the server after changes (keeps everything it has learned)
.\deploy\push_to_server.ps1 -Server ubuntu@IP -Key $HOME\.ssh\oracle.key -CodeOnly

# is it running? recent log lines
ssh -i $HOME\.ssh\oracle.key ubuntu@IP "systemctl status autobot --no-pager; sudo tail -n 20 /var/lib/autobot/state/daemon.log"

# stop trading immediately (research keeps running); delete the file to allow trading again
ssh -i $HOME\.ssh\oracle.key ubuntu@IP "sudo -u autobot touch /var/lib/autobot/state/STOP_TRADING"

# stop everything / start again
ssh -i $HOME\.ssh\oracle.key ubuntu@IP "sudo systemctl stop autobot autobot-dashboard"
ssh -i $HOME\.ssh\oracle.key ubuntu@IP "sudo systemctl start autobot autobot-dashboard"
```

## Things to know

- **Resizing on Oracle later:** stop the instance, Edit > Edit shape > 4 OCPUs / 24 GB,
  start it. The bot comes back on its own and uses the extra cores.
- **Live trading on a server:** use the direct Tradovate API mode (`AUTOBOT_BROKER=tradovate`).
  Webhook mode reads real-time bars from TradingView Desktop, which does not exist on a server.
  Put credentials in `.env` on your PC and push again; the file is copied with owner-only
  permissions and deleted from the upload folder.
- **Yahoo data from cloud IPs** is occasionally rate-limited. A failed pull is logged on the
  dashboard and retried at the next end-of-day review (it pulls the last 6 days each time).
- **Moving back to your PC:** stop the server services, copy `/var/lib/autobot/state` back
  into `%LOCALAPPDATA%\autobot\state`, then run `scripts\start_bot.ps1` and
  `scripts\install_autostart.ps1`.
