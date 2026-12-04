
## VidyaGym issues
- `vidyagym/gym/qualification/validity.py:168` builds `Episode(..., done=done, ...)`, but `Episode`
  (`vidyagym/gym/rollout.py:25`) has no `done` field (it is a read-only property derived from
  `terminated`/`truncated`). Every random/validity rollout therefore raises
  `TypeError: Episode.__init__() got an unexpected keyword argument 'done'`, so `qualify` fails
  at `random_signal` regardless of package contents. Not fixable from the workspace; VidyaGym
  must pass `terminated=`/`truncated=` instead (e.g. `terminated=done`).
