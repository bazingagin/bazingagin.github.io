import { defineConfig } from 'vitest/config';

// Unit tests cover the pure logic in src/lib (no DOM). UI code under src/os is
// exercised in the browser instead.
export default defineConfig({
  test: {
    include: ['src/lib/**/*.test.ts'],
    environment: 'node',
    coverage: {
      provider: 'v8',
      include: ['src/lib/**/*.ts'],
      exclude: ['src/lib/**/*.test.ts', 'src/lib/flock/render.ts', 'src/lib/flock/runner.ts', 'src/lib/flock/text-points.ts'],
      thresholds: { lines: 80, functions: 80, branches: 70, statements: 80 },
    },
  },
});
