# Dataset Verification Report: BanglaPSG Civic Grievance Dataset (Supplementary Dataset)

## 1. Executive Summary
- **Total Records Downloaded**: 6,105
- **Valid Non-Empty Text Records**: 6,105 (100.00%)
- **Exact Row Duplicates**: 0
- **Total Columns**: 4

## 2. Schema and Missing Value Analysis
| Column Name | Data Type | Missing Count | Missing % |
| :--- | :--- | :---: | :---: |
| `No.` | int64 | 0 | 0.00% |
| `Grievance Text` | object | 0 | 0.00% |
| `Category` | object | 0 | 0.00% |
| `Severity` | object | 0 | 0.00% |

## 3. Text Characteristics (`Grievance Text`)
- **Character Length**: Mean = 125.78, Median = 106.0, Min = 8, Max = 762
- **Word Count**: Mean = 21.41, Median = 18.0, Min = 2, Max = 125

## 4. Class Distribution & Labels
### Distribution for `Category` (Total Distinct: 6)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `Road & Transport` | 1,061 | 17.38% |
| `Food` | 1,036 | 16.97% |
| `Waste` | 1,015 | 16.63% |
| `Healthcare` | 1,015 | 16.63% |
| `Electricity` | 1,007 | 16.49% |
| `Water` | 971 | 15.90% |

### Distribution for `Severity` (Total Distinct: 3)
| Class / Category | Count | Percentage |
| :--- | :---: | :---: |
| `Medium` | 2,464 | 40.36% |
| `Low` | 1,988 | 32.56% |
| `High` | 1,653 | 27.08% |

## 5. Dataset Observations & Limitations

- **Supervised Targets**: 
  - Domain Category: Exactly 6 public service categories (`Road & Transport`, `Electricity`, `Waste`, `Water`, `Healthcare`, `Food`).
  - Severity Level: Exactly 3 severity levels (`High`, `Medium`, `Low`), annotated by native Bangla speakers.
- **Natural Language**: Full Bangla Unicode text with genuine informal grammar, colloquial complaints, dialectal variations, and social media reporting styles.
- **Benchmarking Value**: Crucial benchmark control because it provides genuine human-annotated severity ground truth, allowing direct validation of NLI urgency predictions and cross-lingual zero-shot classification without synthetic proxies.

