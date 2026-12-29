# 联合训练准入

唯一执行路线：feedback。两份 NS 已形成完整 3000 步端点；未读取其自主评测成绩。所有原 N 不同监督至少保留一次，仅同一原决策的第 4、8、12…次曝光以匹配标签替换。

```json
{
  "budget": {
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
  "exposure": {
    "P_1222251": {
      "arm": "P",
      "order": "1222251",
      "positions": {
        "repair": 13782,
        "retain": 9000,
        "prefix": 1218
      },
      "target_cases": 15,
      "target_positions": 4510,
      "replaced_positions": 1063,
      "target_fraction": 0.23569844789356983,
      "global_fraction": 0.04429166666666667,
      "all_original_decisions_retained": true,
      "pool_decisions": 39,
      "source": "fixed matched pool, every fourth occurrence of the same original decision"
    },
    "J_1222251": {
      "arm": "J",
      "order": "1222251",
      "positions": {
        "repair": 13782,
        "retain": 9000,
        "prefix": 1218
      },
      "target_cases": 15,
      "target_positions": 4510,
      "replaced_positions": 1063,
      "target_fraction": 0.23569844789356983,
      "global_fraction": 0.04429166666666667,
      "all_original_decisions_retained": true,
      "pool_decisions": 39,
      "source": "fixed matched pool, every fourth occurrence of the same original decision"
    },
    "P_1222252": {
      "arm": "P",
      "order": "1222252",
      "positions": {
        "repair": 13709,
        "prefix": 1291,
        "retain": 9000
      },
      "target_cases": 15,
      "target_positions": 4505,
      "replaced_positions": 1067,
      "target_fraction": 0.23684794672586015,
      "global_fraction": 0.044458333333333336,
      "all_original_decisions_retained": true,
      "pool_decisions": 39,
      "source": "fixed matched pool, every fourth occurrence of the same original decision"
    },
    "J_1222252": {
      "arm": "J",
      "order": "1222252",
      "positions": {
        "repair": 13709,
        "prefix": 1291,
        "retain": 9000
      },
      "target_cases": 15,
      "target_positions": 4505,
      "replaced_positions": 1067,
      "target_fraction": 0.23684794672586015,
      "global_fraction": 0.044458333333333336,
      "all_original_decisions_retained": true,
      "pool_decisions": 39,
      "source": "fixed matched pool, every fourth occurrence of the same original decision"
    }
  }
}
```
