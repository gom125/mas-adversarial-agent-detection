# MA-CSQA 공격자 식별 실험

## Windows에서 실행

1. 이 폴더를 탐색기에서 열고 주소창에 `powershell`을 입력한 뒤 Enter를 누릅니다.
2. 첫 실행에서는 아래 명령을 입력합니다. Python 3.12를 권장합니다. 필요한 패키지나 데이터가 없으면 내려받습니다.

```powershell
.\Run_Experiment.cmd
```

패키지가 설치돼 있고 `data/`에 JSON 두 개를 넣었다면, 인터넷 연결 없이 실행합니다.

```powershell
.\Run_Experiment.cmd --offline
```

CMD 창에서는 앞의 `.\`를 빼도 됩니다. Windows 이외 환경에서는 `python reproduce.py`로 실행합니다.

## 파일별 역할

| 파일 | 역할 |
|---|---|
| `reproduce.py` | 환경·데이터 준비, 실험 실행, 참조 결과와 비교 |
| `mas_xg_benchmark.py` | MA-CSQA 분할과 평가. Ridge 응답 예측기를 학습하고, Baseline MLP와 두 제안 설정의 학습을 실행 |
| `mas_role_detector.py` | 텍스트 벡터화와 MLP 학습 구현. Baseline MLP와 두 제안 설정이 같은 MLP를 사용 |
| `comparison_baselines.py` | 비교군 구현. 순차 GRU는 학습하고, FJ-β는 점수만 계산 |
| `plot_results.py` | 학습 결과에서 성능표와 그래프 생성 |

## 데이터와 출력

저자의 [4라운드 학습·평가용 JSON](https://github.com/XG-Guard/XG-Guard/blob/main/MA_CSQA_local_train_dataset.json)과 [1라운드 확인용 JSON](https://github.com/XG-Guard/XG-Guard/blob/main/MA_CSQA_local_test_dataset.json)을 `data/`에 넣습니다. 실험은 4라운드 파일을 원 질문 단위로 다시 분할하며, 1라운드 파일은 형식과 해시 확인에만 사용합니다. 데이터 SHA-256은 `reference_results.json`에서 확인할 수 있습니다.

콘솔에는 분할별 학습 건수, 정규화 방식, 24 epoch 등 학습 설정이 표시됩니다. 마지막에 `Reference match: True`가 나오면 참조 결과와 일치합니다. 지표 6개가 담긴 표는 `results/metrics_table.csv`, Ablation Study 그래프는 `results/figure_2_ablation.png`에 저장됩니다.

출처: [XG-Guard / MA-CSQA](https://aclanthology.org/2026.acl-long.1407/) · [FJ-Guard](https://aclanthology.org/2026.inlg-long.23/) · [GRU](https://aclanthology.org/D14-1179/)
