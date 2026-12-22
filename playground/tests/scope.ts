import { type EffectScope, effectScope } from "vue";

/**
 * Runs a composable inside its own effect scope, as a component's setup would.
 * Stopping the scope stands in for unmounting: watchers stop and `onScopeDispose` runs.
 */
export function runInScope<T>(create: () => T): { scope: EffectScope; result: T } {
  const scope = effectScope();
  const result = scope.run(create);
  if (result === undefined) {
    throw new Error("The effect scope is not active");
  }
  return { scope, result };
}
