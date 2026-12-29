# NS 与 H3 预注册运行锁

逐槽恢复原 S2 分区；仅替换 S29 修正位置，不改变 prefix/retain、双 rank、训练时钟和损失。H3 机会仅由原始首次五 tick 介入官方失败、实际已训练名义时钟、原专家日程及固定两窗产生。所有潜在训练臂和评测轮换在新数据产生前锁定。

```json
{
  "S_cases": 29,
  "S_sources": 17,
  "delta_cases": 13,
  "delta_sources": 12,
  "orders": {
    "1222251": {
      "order": "1222251",
      "arm": "NS",
      "steps": 3000,
      "positions": {
        "repair": 13782,
        "retain": 9000,
        "prefix": 1218
      },
      "target_repair_positions": 8694,
      "unique_short_decisions": 45,
      "unique_original_target_decisions": 301,
      "semantic_equal_to_C_cases": 16,
      "semantic_difference_cases": 13,
      "initialization": "RC102/u10000",
      "optimizer": "new FP32 fused AdamW",
      "recipe": {
        "lr": 8e-06,
        "warm": 80,
        "cool": 900,
        "mode": "tracking",
        "preserve": 1,
        "cap": 0,
        "denoising_points": 4,
        "global_slots": 8,
        "ranks": 2
      }
    },
    "1222252": {
      "order": "1222252",
      "arm": "NS",
      "steps": 3000,
      "positions": {
        "repair": 13709,
        "prefix": 1291,
        "retain": 9000
      },
      "target_repair_positions": 8660,
      "unique_short_decisions": 45,
      "unique_original_target_decisions": 301,
      "semantic_equal_to_C_cases": 16,
      "semantic_difference_cases": 13,
      "initialization": "RC102/u10000",
      "optimizer": "new FP32 fused AdamW",
      "recipe": {
        "lr": 8e-06,
        "warm": 80,
        "cool": 900,
        "mode": "tracking",
        "preserve": 1,
        "cap": 0,
        "denoising_points": 4,
        "global_slots": 8,
        "ranks": 2
      }
    }
  },
  "H3_original_failures": 33,
  "H3_clock_counts": {
    "10": 33,
    "20": 33
  },
  "H3_reachable_clock_counts": {
    "10": 33,
    "20": 28
  },
  "noise_validation_offset": 20261229,
  "all_route_budgets": {
    "feedback": {
      "arms": [
        "N",
        "C",
        "NS",
        "P",
        "J"
      ],
      "heads": 6,
      "updates": 18000,
      "episodes": 2800
    },
    "single_diagnostic": {
      "arms": [
        "N",
        "C",
        "NS",
        "PS",
        "JS"
      ],
      "heads": 6,
      "updates": 18000,
      "episodes": 2800
    },
    "compression_only": {
      "arms": [
        "N",
        "C",
        "NS"
      ],
      "heads": 2,
      "updates": 6000,
      "episodes": 1680
    }
  },
  "prediction": {
    "H2": "N > NS; C versus NS independently tested",
    "H3": "J > P and J > N; secondary JS versus PS only if prescribed"
  },
  "aliases": {},
  "training_authorization": "NS two heads now; joint heads only after route and NS endpoints published"
}
```
