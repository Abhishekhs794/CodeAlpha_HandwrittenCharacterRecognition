export interface ClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface SplitMetrics {
  accuracy: number;
  support: number;
  macro: { precision: number; recall: number; f1: number };
  weighted: { precision: number; recall: number; f1: number };
  perClass: ClassMetric[];
  confusion: number[][];
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  trainAcc: number;
  mnistAcc: number;
  lettersAcc: number;
}

export interface MetricsFile {
  training: {
    epochs: number;
    batchSize: number;
    optimizer: string;
    learningRate: number;
    parameters: number;
    trainSize: number;
    mnistTrain: number;
    emnistTrain: number;
    durationSec: number;
    augmentation: string;
    augmentNote: string;
  };
  history: EpochRecord[];
  digits: SplitMetrics;
  letters: SplitMetrics;
}

export interface SampleFile {
  size: number;
  source: string;
  images: string[];
  labels: number[];
  preds: number[];
  confidence: number[];
  top3: { label: string; p: number }[][];
}
