# Distributing the FIJI commands through an update site

Most FIJI plugins install from an update site (Help > Update... > Manage update sites): CSBDeep, StarDist, SIMcheck, DeepImageJ and the UiT group's own MUSICAL (site `Sebsacuna`). sim-softcond can be offered the same way. The update site carries the two FIJI commands. The engine (Python, PyTorch and the models, about 1.3 GB) still comes from the one-click installer, as DeepImageJ and Cellpose set up their Python engines outside the update site.

## What the site carries

`bash installer/stage-update-site.sh` lays the files out in `dist/update-site/`:

```
scripts/Plugins/SIM_SoftCond/SIM_SoftCond_Reconstruct.ijm
scripts/Plugins/SIM_SoftCond/SIM_SoftCond_Adapt_to_my_microscope.ijm
```

They are the files in `fiji/` with no install path filled in. Installed from the site, the commands look for the engine in `SIMSOFTCOND_HOME`, then in the installer's default folder (`%LOCALAPPDATA%\sim-softcond` on Windows, `~/Library/Application Support/sim-softcond` on macOS, `~/.local/share/sim-softcond` on Linux). Without an engine they stop with one message that links the installer. Tested in a real FIJI 2.x on Linux, with and without an engine.

## For a user, once the site exists

1. In FIJI: Help > Update... > Manage update sites, tick **SIM-SoftCond** (or Add Unlisted Site with its URL), Apply and Close, Apply changes, restart FIJI.
2. Run the installer for your system from the release page once, with FIJI skipped: `bash install.sh --no-fiji` on macOS and Linux, `install.ps1 -NoFiji` on Windows (the double-click installers also work, they then write the same two commands with their paths filled in).

## Setting the site up (the repository owner, once)

A personal update site on sites.imagej.net is tied to an account in the owner's name, so this step is the owner's:

1. Follow imagej.net's guide to personal update sites (https://imagej.net/update-sites/setup) to create the site, for example `SIM-SoftCond`.
2. Copy the staged `scripts/` folder into a FIJI that has the site added, open Help > Update..., and upload the two files to the site with the updater.
3. To be listed for everyone, ask for the site to be added to the list of update sites (same guide).

Each release: run `installer/stage-update-site.sh`, copy, upload. The updater shows users a new version when the files change.
