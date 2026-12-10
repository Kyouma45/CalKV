# Source from zsh queue scripts. One "heavy" job at a time on this 32 GB Mac: joint training (~17 GB MPS) and CPU
# evals never overlap (two hangs, 2026-11-23 and 2026-11-25). Layer-local GPU training does not take the lock.
# The lock is a directory holding the owner's PID; a dead owner's lock is reclaimed. /tmp is cleared at boot.
AMTR_LOCK=/tmp/amtr_heavy.lock
heavy_lock() {
  while ! mkdir $AMTR_LOCK 2>/dev/null; do
    local owner=$(cat $AMTR_LOCK/pid 2>/dev/null)
    if [ -n "$owner" ] && ! kill -0 $owner 2>/dev/null; then rm -rf $AMTR_LOCK; continue; fi
    sleep 30
  done
  echo $$ > $AMTR_LOCK/pid
}
heavy_unlock() { rm -rf $AMTR_LOCK; sleep 45; }  # pause so pollers (30 s) get a turn: back-to-back re-locking starved them
