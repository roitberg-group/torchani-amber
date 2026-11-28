# Instructions for agents

## Updating Amber and re-vendoring the interface

Changes to the interface (e.g. the signatures in `interface/interface.yaml`) also require
updating the Amber callers (sander and pmemd) and re-vendoring the interface into Amber.

Only do this after the user has committed the changes in this repo, and the git staging
area and index are clean. At that point, ask the user whether it is needed. Don't do it
without asking.

The Amber repo is `~/Repos/amber` (origin is `gitlab.ambermd.org/amber/amber.git`). The
work is done on a stack of three branches:

- `feature/ipickering/mlmm-stack-1-improve-mlip-interface-config-parsing`
- `feature/ipickering/mlmm-stack-2-minimal-pmemd-mlmm`
- `feature/ipickering/mlmm-stack-3-pme-and-ewald-potential-and-field`

Steps:

1. Always check first that the three stack branches exist (`git branch --list
   '*mlmm-stack-*'`), that each is in sync with its origin branch, and that
   `~/Repos/amber` is clean. If any of these fail, stop and tell the user.
2. Check out `mlmm-stack-1`.
3. Update the sander and pmemd callers on `mlmm-stack-1`:
   `AmberTools/src/sander/external.F90` and `src/pmemd/src/external.F90`.
4. Re-vendor the interface by running `~/Repos/ani-amber/make_vendored_tarball.sh
   --apply`. It creates the tarball, replaces `AmberTools/src/mlip-interface` in
   `~/Repos/amber` with its contents, and deletes the tarball. It refuses to run if this
   repo has uncommitted or untracked changes.
5. Commit the caller updates and the vendored interface on `mlmm-stack-1`, as
   "Update mlip-interface: <summary>".
6. Merge up the stack, with merge commits (`git merge --no-edit`, not rebase):
   `mlmm-stack-1` into `mlmm-stack-2`, then `mlmm-stack-2` into `mlmm-stack-3`. Resolve
   conflicts, if any, by asking the user.
7. Push the three branches to gitlab: `git push origin <branch>` for each.
