import { defineConfig, devices } from '@playwright/test';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const projectRoot = resolve('..');
const venvPython = join(
  projectRoot,
  '.venv',
  process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python',
);
const python = process.env.RESEARCH_E2E_PYTHON || (existsSync(venvPython) ? venvPython : 'python');
const testData = mkdtempSync(join(tmpdir(), 'research-agent-e2e-'));
const visualE2E = process.env.RESEARCH_E2E_GPU === '1';
const multiroundE2E = process.env.RESEARCH_E2E_MULTIR === '1';
const localQwenE2E = process.env.RESEARCH_E2E_LOCAL_QWEN_2B === '1';
const qwenE2E = localQwenE2E ? '' : process.env.RESEARCH_E2E_QWEN_URL || '';

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  reporter: [['list'], ['html', { open: 'never' }]],
  webServer: process.env.E2E_BASE_URL
    ? undefined
    : [
        ...(multiroundE2E
          ? [
              {
                command: `"${python}" frontend/e2e/fixtures/multiround_model_stub.py`,
                cwd: projectRoot,
                url: 'http://127.0.0.1:8891/health',
                reuseExistingServer: false,
                timeout: 60_000,
              },
            ]
          : []),
        {
          command: `"${python}" -m research_agent.cli --port 8876`,
          cwd: projectRoot,
          url: 'http://127.0.0.1:8876/api/health',
          reuseExistingServer: false,
          timeout: 60_000,
          env: {
            RESEARCH_DATA_DIR: testData,
            RESEARCH_MODEL_BASE_URL: multiroundE2E
              ? 'http://127.0.0.1:8891/v1'
              : 'https://api.deepseek.com/v1',
            RESEARCH_MODEL_NAME: multiroundE2E ? 'fixture-model' : '',
            RESEARCH_MODEL_API_KEY: multiroundE2E ? 'fixture-only' : '',
            RESEARCH_MODEL_ALLOW_NO_KEY: 'false',
            RESEARCH_API_TOKEN: process.env.E2E_API_TOKEN || '',
            RESEARCH_SEARCH_API_KEY: '',
            RESEARCH_EMBEDDING_BASE_URL: '',
            RESEARCH_EMBEDDING_MODEL: '',
            RESEARCH_EMBEDDING_API_KEY: '',
            RESEARCH_RANKER_PATH: '',
            RESEARCH_CROSS_ENCODER_PATH: '',
            RESEARCH_CROSS_ENCODER_URL: '',
            RESEARCH_CROSS_ENCODER_TOKEN: '',
            RESEARCH_MULTIMODAL_RERANKER_PATH: localQwenE2E
              ? join(projectRoot, 'models/Qwen3-VL-Reranker-2B-4bd860ac')
              : '',
            RESEARCH_MULTIMODAL_RERANKER_URL: qwenE2E,
            RESEARCH_MULTIMODAL_RERANKER_TOKEN: qwenE2E ? process.env.RESEARCH_E2E_QWEN_TOKEN || '' : '',
            RESEARCH_MULTIMODAL_RERANKER_QUANTIZATION: localQwenE2E ? 'nf4' : 'none',
            RESEARCH_VISUAL_MODEL_DIR: visualE2E
              ? join(projectRoot, 'models/siglip2-base-patch16-512-a89f5c50')
              : '',
            RESEARCH_COLSMOL_ADAPTER_DIR: visualE2E
              ? join(projectRoot, 'models/colsmol-500m-local-0aaa9726')
              : '',
            RESEARCH_COLSMOL_BASE_DIR: visualE2E ? join(projectRoot, 'models/colsmol-base-650243e9') : '',
            RESEARCH_VISUAL_DEVICE: visualE2E ? 'cuda' : 'cpu',
            RESEARCH_IMAGE_VISUAL_DEVICE: localQwenE2E ? 'cpu' : 'inherit',
            HF_HUB_OFFLINE: '1',
            RESEARCH_FRONTEND_DIR: resolve('dist'),
          },
        },
      ],
  use: {
    baseURL: process.env.E2E_BASE_URL || 'http://127.0.0.1:8876',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
});
