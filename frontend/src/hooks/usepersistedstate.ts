import { useEffect, useState, type Dispatch, type SetStateAction } from "react";

/** useState whose value is mirrored into localStorage (as `String(value)`) whenever it changes.
 *  Reading the initial value back (and parsing it) stays with the caller's `initial` initializer,
 *  since number/boolean parsing and clamping are site-specific. Writes swallow storage errors
 *  (private mode / disabled storage): the in-memory state still works, it just isn't persisted. */
export function usePersistedState<T>(
  key: string,
  initial: () => T
): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(initial);

  useEffect(() => {
    try {
      localStorage.setItem(key, String(value));
    } catch {
      // Ignore disabled storage.
    }
  }, [key, value]);

  return [value, setValue];
}
