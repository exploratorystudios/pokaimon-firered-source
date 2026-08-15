"""How many CPUs this process may actually use.

`os.cpu_count()` reports the machine's CPU count, not this container's share of
it. In a cgroup-limited environment - Lightning, Kaggle, Colab, docker, CI -
those numbers differ, often by a lot, and using the wrong one spawns dozens of
processes to timeshare a handful of cores. The symptom is exactly what it looks
like: no speedup, and every core showing light load.

Three sources, and the smallest wins:

    sched_getaffinity   the CPUs this process is pinned to (taskset, numactl)
    cgroup v2 cpu.max   quota/period, e.g. "400000 100000" is 4 CPUs
    cgroup v1 cfs_quota cpu.cfs_quota_us / cpu.cfs_period_us

    python gen3_cpu.py     # print what each source reports
"""
import os

CGROUP_V2 = '/sys/fs/cgroup/cpu.max'
CGROUP_V1_QUOTA = '/sys/fs/cgroup/cpu/cpu.cfs_quota_us'
CGROUP_V1_PERIOD = '/sys/fs/cgroup/cpu/cpu.cfs_period_us'


def _read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def affinity_cpus():
    """CPUs this process is scheduled on, or None if unavailable."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def cgroup_cpus():
    """The cgroup CPU quota as a whole number of CPUs, or None if unlimited."""
    raw = _read(CGROUP_V2)
    if raw:
        parts = raw.split()
        if len(parts) == 2 and parts[0] != 'max':
            try:
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, quota // period)
            except ValueError:
                pass
    quota, period = _read(CGROUP_V1_QUOTA), _read(CGROUP_V1_PERIOD)
    if quota and period:
        try:
            q, p = int(quota), int(period)
            if q > 0 and p > 0:
                return max(1, q // p)
        except ValueError:
            pass
    return None


def available_cpus(reserve=0):
    """The number of processes worth starting.

    `reserve` leaves cores free for the parent, which matters when a notebook
    kernel is doing work of its own between batches.
    """
    counts = [c for c in (affinity_cpus(), cgroup_cpus(), os.cpu_count()) if c]
    n = min(counts) if counts else 1
    return max(1, n - reserve)


def describe():
    return (f'os.cpu_count()={os.cpu_count()}  '
            f'sched_getaffinity={affinity_cpus()}  '
            f'cgroup_quota={cgroup_cpus()}  '
            f'-> using {available_cpus()}')


if __name__ == '__main__':
    print(describe())
    if os.cpu_count() and available_cpus() < os.cpu_count():
        print(f'\nNOTE: this container is limited to {available_cpus()} CPUs '
              f'even though the host reports {os.cpu_count()}.')
        print('Starting more processes than that will not go faster; they will '
              'timeshare, and every core will look lightly loaded.')
