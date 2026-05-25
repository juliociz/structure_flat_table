# 🔬 Beyond Flat Tables: Does Structure Matter?

> **Project** · April 30 – June 30, 2026 · 9 weeks An empirical study of whether **relational data structure**improves machine learning performance, by comparing classical tabular approaches (XGBoost / LightGBM) against **Relational Deep Learning (RDL)** methods on the RelBench benchmark.

## 1. Context and Motivation

Relational machine learning addresses prediction problems in which data are distributed across **multiple interlinked tables**, with entities connected through **primary–foreign key relationships** rather than being represented as a single flat feature matrix.

Recent advances in **Relational Deep Learning (RDL)** treat such databases as **heterogeneous temporal graphs**, enabling graph neural network (GNN) architectures to learn jointly from entity attributes and inter-table relational structure.

## 2. Research Question

> Does explicitly modeling relational structure lead to better ML performance — and by how much — compared to approaches trained on flat single-table baselines?

## 3. Task

This project is an **empirical investigation** of the question above. It involves:

- Comparing a spectrum of approaches, ranging from **tree-based ensembles** (XGBoost, LightGBM) on flat tables to **Graph Neural Networks** on the relational graph representation.
- Grounding the study in **RelBench**, a standardized benchmark for deep learning on relational databases, which provides reproducible dataset splits, task definitions, and evaluation protocols.
- Producing a fair, controlled comparison between flat-table and relational approaches.

## 4. Tools and Resources

- **Benchmark:** RelBench (relbench.stanford.edu)
- **Modeling stack:** RDL (Relational Deep Learning) frameworks, XGBoost / LightGBM for baselines
- **Engineering:** GitHub for version control, Weights & Biases (W&B) for experiment tracking

## 5. Execution Plan

**Immediate next steps**

- Set up baseline flat-table models (XGBoost / LightGBM) on the first RelBench task.
- Define evaluation metrics and a reproducible train / validation / test split protocol.
- Implement one relational baseline and one GNN baseline for comparison.
- Create an experiment tracking template (model, features, metric, runtime).

**Definition of done for Week 1**

- A reproducible baseline training pipeline using one flat-table model.
- A first comparative results table (flat baseline vs. one relational model).
- A clear list of bottlenecks and data-quality issues.

## 6. Project Dashboard

| Field       | Detail                                                     |
| ----------- | ---------------------------------------------------------- |
| 🎯 Objective | Compare tabular vs. relational approaches on ML benchmarks |
| 📅 Start     | April 30, 2026                                             |
| 🏁 End       | June 30, 2026                                              |
| 🗓️ Duration  | 9 weeks                                                    |
| 📊 Tools     | RelBench, RDL, GitHub, W&B                                 |

## 7. Milestone Schedule

| #    | Milestone                | Date          | Status        |
| ---- | ------------------------ | ------------- | ------------- |
| M0   | 🚀 Kickoff meeting        | Apr 30, 2026  | ✅ Done        |
| M1   | 📄 Research plan ready    | May 11, 2026  | ⏳ In progress |
| M2   | 🔧 Data pipeline ready    | May 18, 2026  | 🔲 To do       |
| M3   | 📊 Baseline ready         | May 28, 2026  | 🔲 To do       |
| M4   | 🧠 GNN prototype ready    | June 8, 2026  | 🔲 To do       |
| M5   | 🔍 Preliminary results    | June 15, 2026 | 🔲 To do       |
| M6   | 📈 Extended results ready | June 22, 2026 | 🔲 To do       |
| M7   | 📝 Draft report ready     | June 29, 2026 | 🔲 To do       |
| M8   | 🎯 Final submission       | June 30, 2026 | 🔲 To do       |

## 8. Workspace Structure

The Notion workspace also contains the following supporting pages and databases:

- 👥 **Team Members** (database)
- 📋 **Project Tasks** (database)
- 📂 **Project Phases**
- 🤝 **Workflow & Team Rules**
- ⚠️ **Risk Register** (database)
- 🔗 **Resources & Links**
- 📚 **Working Documentation**
- 📘 **README: Onboarding**
- 💬 **Team Notes** — free-form space for decisions, observations, and team questions.

## 9. References

- Dwivedi et al., *Relational Deep Learning: Challenges, Foundations and Next-Generation Architectures* (2025).
- Fey et al., *RelBench: Relational Deep Learning Benchmark* — https://relbench.stanford.edu/

## 10. Supervisor

**Nikola Simidjievski** — nikola.simidjievski@telecom-paris.fr

------

*Last updated: May 3, 2026*