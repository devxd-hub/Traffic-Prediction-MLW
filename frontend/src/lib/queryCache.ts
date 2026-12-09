/**
 * Lightweight client-side TTL query cache & in-flight request deduplicator.
 * Prevents redundant API round-trips across rapid route transitions or control switches
 * while supporting explicit manual refresh and stale-data detection.
 */

export interface CachedResult<T> {
  data: T;
  fetchedAtMs: number;
  fetchedAtUtc: string;
  fromCache: boolean;
  isStale: boolean;
}

interface CacheEntry<T> {
  data: T;
  fetchedAtMs: number;
  fetchedAtUtc: string;
}

const DEFAULT_TTL_MS = 30_000;
const cacheStore = new Map<string, CacheEntry<unknown>>();
const inflightRequests = new Map<string, Promise<CacheEntry<unknown>>>();

export async function fetchWithQueryCache<T>(
  key: string,
  fetcher: () => Promise<T>,
  options?: {
    ttlMs?: number;
    forceRefresh?: boolean;
  },
): Promise<CachedResult<T>> {
  const ttlMs = options?.ttlMs ?? DEFAULT_TTL_MS;
  const now = Date.now();
  const existing = cacheStore.get(key) as CacheEntry<T> | undefined;

  if (!options?.forceRefresh && existing && now - existing.fetchedAtMs < ttlMs) {
    return {
      data: existing.data,
      fetchedAtMs: existing.fetchedAtMs,
      fetchedAtUtc: existing.fetchedAtUtc,
      fromCache: true,
      isStale: false,
    };
  }

  let inflight = inflightRequests.get(key) as Promise<CacheEntry<T>> | undefined;
  if (!inflight || options?.forceRefresh) {
    inflight = fetcher()
      .then((data) => {
        const entry: CacheEntry<T> = {
          data,
          fetchedAtMs: Date.now(),
          fetchedAtUtc: new Date().toISOString(),
        };
        cacheStore.set(key, entry as CacheEntry<unknown>);
        return entry;
      })
      .finally(() => {
        inflightRequests.delete(key);
      });
    inflightRequests.set(key, inflight as Promise<CacheEntry<unknown>>);
  }

  const resolved = await inflight;
  return {
    data: resolved.data,
    fetchedAtMs: resolved.fetchedAtMs,
    fetchedAtUtc: resolved.fetchedAtUtc,
    fromCache: false,
    isStale: Date.now() - resolved.fetchedAtMs >= ttlMs,
  };
}

export function clearQueryCache(prefix?: string): void {
  if (!prefix) {
    cacheStore.clear();
    inflightRequests.clear();
    return;
  }
  for (const key of cacheStore.keys()) {
    if (key.startsWith(prefix)) {
      cacheStore.delete(key);
    }
  }
}

export function getCacheTimestampUtc(key: string): string | null {
  const entry = cacheStore.get(key);
  return entry ? entry.fetchedAtUtc : null;
}
