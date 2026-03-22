/**
 * @file index.ts
 * LM Studio plugin entry point.
 * Registers three hooks:
 *   1. configSchematics — settings UI
 *   2. toolsProvider     — 5 memory tools
 *   3. promptPreprocessor — auto-inject memories
 */

import { configSchematics } from "./config";
import { toolsProvider } from "./toolsProvider";
import { promptPreprocessor } from "./preprocessor";
import type { PluginContext } from "./pluginTypes";

export async function main(context: PluginContext) {
  context.withConfigSchematics(configSchematics);
  context.withToolsProvider(toolsProvider);
  context.withPromptPreprocessor(promptPreprocessor);
}
