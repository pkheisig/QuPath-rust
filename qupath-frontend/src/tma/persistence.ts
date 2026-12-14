import type { TmaBinding } from './api';
import type { TmaGetResponse, TmaGrid, TmaSaveResponse } from './types';

export interface TmaSlideTarget {
  slideIndex: number;
  projectPath: string;
  entryId: string;
  slideKey: string;
}

export interface TmaConfirmedSnapshot {
  grid: TmaGrid | null;
  storagePath: string | null;
}

export interface TmaPersistenceHooks {
  getActiveSlideKey: () => string;
  setSavingForActive: (saving: boolean) => void;
  applyServerStateForActive: (res: {
    grid: TmaGrid | null;
    storagePath: string | null;
    selectFirstCore?: boolean;
    undoGrid?: TmaGrid | null;
    bumpSyncRev?: boolean;
  }) => void;
  onError: (err: unknown) => void;
  onToast?: (msg: string) => void;
  api: {
    get: (idx: number, signal: AbortSignal | undefined, binding: TmaBinding) => Promise<TmaGetResponse>;
    save: (idx: number, grid: TmaGrid | null, binding: TmaBinding) => Promise<TmaSaveResponse>;
    importQptma: (
      idx: number,
      content: string,
      z: number,
      t: number,
      binding: TmaBinding,
    ) => Promise<TmaSaveResponse>;
  };
}

export function createTmaPersistence(hooks: TmaPersistenceHooks) {
  let writeChain: Promise<void> = Promise.resolve();
  let globalSeq = 0;
  const pendingWrites = new Set<Promise<boolean>>();
  const pendingBySlide = new Map<string, Set<Promise<boolean>>>();
  const latestSeqBySlide = new Map<string, number>();
  const confirmedBySlide = new Map<string, TmaConfirmedSnapshot>();
  const draftFlushers = new Set<() => void>();

  function registerDraftFlusher(fn: () => void): () => void {
    draftFlushers.add(fn);
    return () => {
      draftFlushers.delete(fn);
    };
  }

  function flushDrafts(): void {
    for (const fn of Array.from(draftFlushers)) {
      fn();
    }
  }

  function recordConfirmed(slideKey: string, grid: TmaGrid | null, storagePath: string | null): void {
    confirmedBySlide.set(slideKey, { grid, storagePath });
  }

  function hasPendingForSlide(slideKey: string): boolean {
    return (pendingBySlide.get(slideKey)?.size ?? 0) > 0;
  }

  async function waitForSlideWrites(slideKey: string): Promise<void> {
    while (true) {
      const set = pendingBySlide.get(slideKey);
      if (!set || set.size === 0) return;
      await Promise.all(Array.from(set));
    }
  }

  function enqueue(
    target: TmaSlideTarget,
    run: (seq: number) => Promise<boolean>,
  ): Promise<boolean> {
    const seq = ++globalSeq;
    latestSeqBySlide.set(target.slideKey, seq);
    if (hooks.getActiveSlideKey() === target.slideKey) {
      hooks.setSavingForActive(true);
    }

    const job = new Promise<boolean>((resolve) => {
      const next = writeChain.then(async () => {
        try {
          const ok = await run(seq);
          resolve(ok);
        } catch {
          resolve(false);
        }
      });
      writeChain = next.catch(() => {});
    });

    pendingWrites.add(job);
    let slideSet = pendingBySlide.get(target.slideKey);
    if (!slideSet) {
      slideSet = new Set();
      pendingBySlide.set(target.slideKey, slideSet);
    }
    slideSet.add(job);

    void job.finally(() => {
      pendingWrites.delete(job);
      const s = pendingBySlide.get(target.slideKey);
      if (s) {
        s.delete(job);
        if (s.size === 0) pendingBySlide.delete(target.slideKey);
      }
    });

    return job;
  }

  async function rollbackAndResync(target: TmaSlideTarget, failedSeq: number): Promise<void> {
    const confirmed = confirmedBySlide.get(target.slideKey);
    if (
      hooks.getActiveSlideKey() === target.slideKey &&
      latestSeqBySlide.get(target.slideKey) === failedSeq
    ) {
      hooks.applyServerStateForActive({
        grid: confirmed?.grid ?? null,
        storagePath: confirmed?.storagePath ?? null,
        bumpSyncRev: true,
      });
      hooks.setSavingForActive(false);
    }

    try {
      const res = await hooks.api.get(target.slideIndex, undefined, {
        projectPath: target.projectPath,
        entryId: target.entryId,
      });
      confirmedBySlide.set(target.slideKey, {
        grid: res.grid,
        storagePath: res.storage_path ?? null,
      });
      if (
        hooks.getActiveSlideKey() === target.slideKey &&
        latestSeqBySlide.get(target.slideKey) === failedSeq
      ) {
        hooks.applyServerStateForActive({
          grid: res.grid,
          storagePath: res.storage_path ?? null,
          bumpSyncRev: true,
        });
      }
    } catch {
      /* Preserve immediate rollback to last confirmed snapshot if resync fails or is stale. */
    }
  }

  function save(
    target: TmaSlideTarget,
    grid: TmaGrid | null,
    opts?: { toastMessage?: string },
  ): Promise<boolean> {
    return enqueue(target, async (seq) => {
      try {
        const res = await hooks.api.save(target.slideIndex, grid, {
          projectPath: target.projectPath,
          entryId: target.entryId,
        });
        confirmedBySlide.set(target.slideKey, {
          grid: res.grid,
          storagePath: res.storage_path ?? null,
        });
        if (
          hooks.getActiveSlideKey() === target.slideKey &&
          latestSeqBySlide.get(target.slideKey) === seq
        ) {
          hooks.applyServerStateForActive({
            grid: res.grid,
            storagePath: res.storage_path ?? null,
          });
          hooks.setSavingForActive(false);
          if (opts?.toastMessage) hooks.onToast?.(opts.toastMessage);
        }
        return true;
      } catch (err) {
        hooks.onError(err);
        if (
          hooks.getActiveSlideKey() === target.slideKey &&
          latestSeqBySlide.get(target.slideKey) === seq
        ) {
          await rollbackAndResync(target, seq);
        }
        return false;
      }
    });
  }

  function importQptma(
    target: TmaSlideTarget,
    content: string,
    z: number,
    t: number,
    prevGrid: TmaGrid | null,
  ): Promise<boolean> {
    return enqueue(target, async (seq) => {
      try {
        const res = await hooks.api.importQptma(target.slideIndex, content, z, t, {
          projectPath: target.projectPath,
          entryId: target.entryId,
        });
        confirmedBySlide.set(target.slideKey, {
          grid: res.grid,
          storagePath: res.storage_path ?? null,
        });
        if (
          hooks.getActiveSlideKey() === target.slideKey &&
          latestSeqBySlide.get(target.slideKey) === seq
        ) {
          hooks.applyServerStateForActive({
            grid: res.grid,
            storagePath: res.storage_path ?? null,
            selectFirstCore: true,
            undoGrid: prevGrid,
            bumpSyncRev: true,
          });
          hooks.setSavingForActive(false);
          if (res.grid) {
            hooks.onToast?.(`Imported ${res.grid.grid_height}×${res.grid.grid_width} TMA grid`);
          }
        }
        return true;
      } catch (err) {
        hooks.onError(err);
        if (
          hooks.getActiveSlideKey() === target.slideKey &&
          latestSeqBySlide.get(target.slideKey) === seq
        ) {
          await rollbackAndResync(target, seq);
        }
        return false;
      }
    });
  }

  async function flushPending(): Promise<boolean> {
    flushDrafts();
    let allOk = true;
    while (pendingWrites.size > 0) {
      const batch = Array.from(pendingWrites);
      const results = await Promise.all(batch);
      if (results.some((ok) => !ok)) allOk = false;
    }
    return allOk;
  }

  return {
    registerDraftFlusher,
    flushDrafts,
    recordConfirmed,
    hasPendingForSlide,
    waitForSlideWrites,
    save,
    importQptma,
    flushPending,
  };
}
