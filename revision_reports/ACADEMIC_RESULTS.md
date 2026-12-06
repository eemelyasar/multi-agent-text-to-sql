# Academic Evaluation Status

The revised system passed 945 automated tests.

## Experiment completion

| Dataset | Completed | Planned |
|---|---:|---:|
| bird_pilot | 8 | 8 |
| turspider_pilot | 4 | 4 |
| bird_final | 0 | 1000 |
| turspider_final | 25 | 200 |

## Matched-question comparison

Methods are compared only on questions completed by all four methods.

### bird_pilot

Common questions: 2

| Method | Correct | Questions | Accuracy | Average tokens | Average seconds |
|---|---:|---:|---:|---:|---:|
| basic_llm | 0 | 2 | 0.0 | 2536.5 | 31.58 |
| rag_llm | 0 | 2 | 0.0 | 5155 | 3.55 |
| single_react | 0 | 2 | 0.0 | 2783 | 1.88 |
| multi_agent | 0 | 2 | 0.0 | 12365.5 | 69.37 |

### turspider_pilot

Common questions: 1

| Method | Correct | Questions | Accuracy | Average tokens | Average seconds |
|---|---:|---:|---:|---:|---:|
| basic_llm | 1 | 1 | 100.0 | 740 | 1.33 |
| rag_llm | 1 | 1 | 100.0 | 1703 | 3.18 |
| single_react | 1 | 1 | 100.0 | 911 | 1.35 |
| multi_agent | 1 | 1 | 100.0 | 7458 | 6.56 |

### bird_final

Common questions: 0

| Method | Correct | Questions | Accuracy | Average tokens | Average seconds |
|---|---:|---:|---:|---:|---:|
| basic_llm | 0 | 0 | None | None | None |
| rag_llm | 0 | 0 | None | None | None |
| single_react | 0 | 0 | None | None | None |
| multi_agent | 0 | 0 | None | None | None |

### turspider_final

Common questions: 6

| Method | Correct | Questions | Accuracy | Average tokens | Average seconds |
|---|---:|---:|---:|---:|---:|
| basic_llm | 5 | 6 | 83.33 | 948.17 | 1.48 |
| rag_llm | 5 | 6 | 83.33 | 1858.5 | 2.03 |
| single_react | 4 | 6 | 66.67 | 1110.67 | 1.49 |
| multi_agent | 4 | 6 | 66.67 | 8814.17 | 37.72 |

## Limitations

- The final academic experiments are incomplete.
- Pilot results are separate from final results.
- The BIRD final experiment has not been started.
- Partial results do not establish overall superiority.
- Provider token usage may be incomplete.
- Multi-Agent token costs include the Answer Agent.
- The local evaluation protocols differ from official leaderboard evaluation.
- TURSpider question turspider_0061 contains a possible reference-query inconsistency involving the pet identifier and pet type.
- Reference SQL was not modified.
- Previous architecture results were excluded.

Known total experiment tokens: 147902
