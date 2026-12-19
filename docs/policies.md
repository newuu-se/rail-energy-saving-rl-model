# Published policies

How trained policies are packaged, released and loaded. See also the [README](../README.md).

Trained policies are not committed. They are published as assets of GitHub Releases
tagged `policy-vX.Y.Z`, so they stay apart from code releases. The inference server
([newuu-se/erl-inference-server](https://github.com/newuu-se/erl-inference-server))
downloads them when its Docker image is built:

```
https://github.com/newuu-se/uzrail-energy-saving-rl-model/releases/download/policy-v1.0.0/erl-policies.tar.gz
```

The asset `erl-policies.tar.gz` contains these files:

```
policies/
  forward/policy.pth          Tashkent → Khodjikent
  forward/run_config.json
  return/policy.pth           Khodjikent → Tashkent
  return/run_config.json
```

**Loading contract:**
- **`policy.pth`:** the `policy_best.pth` that `main.py train` (or `train --return-trip`)
  writes. It is a `torch.save` state dict and loads with `weights_only=True`. The actor
  keys start with `policy.actor.` or `actor.` and include `sigma_param`. The actor is
  Tianshou 2.0.1's
  `ContinuousActorProbabilistic(preprocess_net=Net(state_shape=(19,), hidden_sizes=[256, 128, 64]), action_shape=(1,), unbounded=True)`.
- **Observation:** the 19 normalized features of `build_observation`
  (`src/erl/env/observation.py`), in that order.
- **Action:** take the Gaussian mean, clip it to [-1, 1] and map it to a = (x + 1) / 2.
  a is the target speed as a fraction of the speed limit, and a < 0.1 means coast.
  Target semantics: `floor`.
- **`run_config.json`:** the training run's settings. The server reads `deadline_s`
  from it (7680 forward, 7560 return in v1.0.0).

**Versioning:** a new or retrained policy gets a new version (`policy-v1.1.0`, …). An
existing release is never edited or replaced, because the server pins its sha256.

**What decides a release:** `policies/manifest.json`. It holds the `version`, the
`candidate` (a pre-release `policy-vX.Y.Z-rc.N` that holds the asset under test), the
asset's `sha256`, and the release `title` and `notes`. The weights themselves are only in
releases, never in git.

**Cutting a release:**

1. Package the two training runs and upload them as a release candidate:
   ```bash
   scripts/package_policies.sh checkpoints checkpoints/return   # prints the sha256
   gh release create policy-v1.1.0-rc.1 erl-policies.tar.gz --prerelease \
     --title "Policies v1.1.0 rc.1" --notes "Release candidate"
   ```
2. On a branch, update `policies/manifest.json` (version, candidate, sha256, title,
   notes) and open a PR into `develop`. The *Check policies* workflow
   (`scripts/fetch_policies.sh` + `scripts/check_policies.py`) downloads the candidate,
   compares its sha256 and checks the layout and the loading contract. The inference
   server can be tested against the candidate's URL meanwhile.
3. Merge `develop` into `main` through a PR, as a merge commit. *Release policies* then
   checks the candidate again and publishes the same file as `policy-v1.1.0`. A push
   whose version is already released publishes nothing.
4. Pin the new tag and sha256 in the inference server.

If a candidate fails, upload a fixed one as `rc.2` and point the manifest at it.
