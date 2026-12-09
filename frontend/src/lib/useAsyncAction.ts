'use client';

import { useCallback, useState } from 'react';
import { ApiClientError } from './api';

export interface AsyncState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
  errorCode: string | null;
}

export function formatApiErrorMessage(err: unknown): { message: string; code: string | null } {
  if (err instanceof ApiClientError) {
    return { message: err.message, code: err.code };
  }
  if (err instanceof Error) {
    return { message: err.message, code: 'UNKNOWN_ERROR' };
  }
  return { message: 'Unexpected request failure.', code: 'UNKNOWN_ERROR' };
}

export function useAsyncAction<TArgs extends unknown[], TResult>(
  fn: (...args: TArgs) => Promise<TResult>,
) {
  const [state, setState] = useState<AsyncState<TResult>>({
    data: null,
    loading: false,
    error: null,
    errorCode: null,
  });

  const run = useCallback(
    async (...args: TArgs): Promise<TResult | null> => {
      setState((prev) => ({ ...prev, loading: true, error: null, errorCode: null }));
      try {
        const result = await fn(...args);
        setState({ data: result, loading: false, error: null, errorCode: null });
        return result;
      } catch (err) {
        const { message, code } = formatApiErrorMessage(err);
        setState((prev) => ({ ...prev, loading: false, error: message, errorCode: code }));
        return null;
      }
    },
    [fn],
  );

  const reset = useCallback(() => {
    setState({ data: null, loading: false, error: null, errorCode: null });
  }, []);

  return { ...state, run, reset };
}
