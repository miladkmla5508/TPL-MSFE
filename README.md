# Enhancing Automated Trading Systems Knowledge Discovery Through a Novel Fusion Framework in Predicting Stocks Explainable Turning Points

[![Journal](https://img.shields.io/badge/Published%20in-Financial%20Innovation-1f4fd8?style=flat-square)](https://doi.org/your-doi-link)
[![DOI](https://img.shields.io/badge/DOI-10.1186%2Fs40854--026--01021--9-ff6f00?style=flat-square)](https://doi.org/10.1186/s40854-026-01021-9)
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)

[![NumPy](https://img.shields.io/badge/NumPy-2.0.2-013243?logo=numpy&logoColor=white&style=flat-square)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2.2-150458?logo=pandas&logoColor=white&style=flat-square)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.0-8e44ad?style=flat-square)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13.2-4c72b0?style=flat-square)](https://seaborn.pydata.org/)
[![mplfinance](https://img.shields.io/badge/mplfinance-0.12.10b0-34495e?style=flat-square)](https://github.com/matplotlib/mplfinance)

[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-f7931e?logo=scikitlearn&logoColor=white&style=flat-square)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-ff4d4d?style=flat-square)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-9acd32?style=flat-square)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.8-f1c40f?style=flat-square)](https://catboost.ai/)
[![mlxtend](https://img.shields.io/badge/mlxtend-0.23.4-6f42c1?style=flat-square)](http://rasbt.github.io/mlxtend/)

[![TA-Lib](https://img.shields.io/badge/TA--Lib-0.6.8-006400?style=flat-square)](https://ta-lib.org/)
[![yfinance](https://img.shields.io/badge/yfinance-0.2.61-95a5a6?style=flat-square)](https://github.com/ranaroussi/yfinance)
[![Market Calendars](https://img.shields.io/badge/Market%20Calendars-5.2.3-8e44ad?style=flat-square)](https://github.com/rsheftel/pandas_market_calendars)

[![SHAP](https://img.shields.io/badge/SHAP-0.49.1-e74c3c?style=flat-square)](https://shap.readthedocs.io/)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14.5-6c757d?style=flat-square)](https://www.statsmodels.org/)

[![openpyxl](https://img.shields.io/badge/openpyxl-3.1.5-27ae60?style=flat-square)](https://openpyxl.readthedocs.io/)


A novel explainable machine learning-based stock trading system that combines **Turning Points Labeling (TPL)** with **Multi-stage Self-adaptive Feature Engineering (MSFE)** to generate profitable Buy/Sell trading signals.


## Overview

This repository implements an advanced trading system designed to address the fundamental challenge of "Buy Low, Sell High" in stock market trading. By fusing investor trading principles with adaptive feature engineering, the system provides timely, reliable, and substantially profitable Entry/Exit signals.

<p align="center">
  <img src="https://media.springernature.com/full/springer-static/image/art%3A10.1186%2Fs40854-026-01000-0/MediaObjects/40854_2026_1000_Fig1_HTML.png?as=webp" width="500" alt="Image">
</p>

**Key Innovation**: 

- Information fusion framework combining TPL and MSFE for enhanced trading knowledge discovery

- Trading platform that integrates Explainable AI (XAI) to demystify algorithmic performance, including dynamic feature importance, model stability, and regime-specific behavior

- Comprehensive sensitivity and ablation analyses are conducted under diverse parameter configurations to examine the trading system’s behavior in relation to overfitting and the leakage dilemma


## Key Features

- 📊 **Turning Points Labeling (TPL)**: Novel labeling based on actual investor trading principles
- 🔧 **Multi-stage Self-adaptive Feature Engineering (MSFE)**: Advanced feature discovery pipeline
- 🤖 **Model-Agnostic**: Works with tree-based, linear, instance-based, and neural network models
- 🔍 **Explainable AI Platform**: Regime-aware feature importance and actionable insights
- 📈 **Comprehensive Testing**: Validated on 30 NYSE100 stocks from 2012-2023
- 💰 **Two-Sided Trading**: Greedy Long/Short strategy maximizing both buy and sell opportunities

<p align="center">
  <img src="" width="500" alt="Image">
</p>

## 📥 Replication Package

To ensure full reproducibility, we provide:

- ✅ Complete source code
- ✅ Pre-processed datasets with train/test splits
- ✅ Experiment configurations
- ✅ Result files and analysis notebooks


## 📊 Supplementary Materials

- **Part A**: Explainable visualized representation of stocks' trading platform - [PDF Link](#)
- **Part B**: Explainability of feature importance evolution across all windows - [PDF Link](#)
- **Part C**: Table of models' financial performance evaluation - [PDF Link](#)
- **Part D**: The graphical representation of the trading systems' value - [Web Link](#)

## 🤝 Contributing

We welcome contributions from the community!

### How to Contribute

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/trading-tpl-msfe.git
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/improvement
   ```

3. **Make your changes**
   - Write clean, documented code
   - Add tests for new features
   - Update documentation as needed

4. **Commit your changes**
   ```bash
   git commit -am 'Add new feature: description'
   ```

5. **Push to your branch**
   ```bash
   git push origin feature/improvement
   ```

6. **Create a Pull Request**
   - Go to the original repository
   - Click "New Pull Request"
   - Describe your changes clearly

### Types of Contributions

- 🐛 Bug fixes
- ✨ New features
- 📝 Documentation improvements
- 🎨 Code refactoring
- ✅ Test coverage improvements
- 🌐 Translation support

## ⚠️ Disclaimer

**Important Notice**: This code is provided for **research and educational purposes only**.

### Risk Warning

- 📉 **Trading Risk**: Trading in financial markets involves substantial risk of loss
- 💰 **No Guarantees**: Past performance does not guarantee future results
- 🎓 **Educational Use**: This system is intended for academic research and learning
- ⚖️ **Not Financial Advice**: Nothing in this repository constitutes financial advice
- 🔍 **Due Diligence**: Always conduct your own research before making investment decisions
- 👨‍💼 **Consult Professionals**: Consult with qualified financial professionals for investment guidance

### Legal Disclaimer

The authors, contributors, and affiliated institutions:
- Assume **no responsibility** for financial losses incurred through use of this system
- Make **no warranties** regarding the accuracy, reliability, or profitability of the system
- Do **not endorse** any specific trading strategies or investment decisions
- Are **not liable** for any damages resulting from the use of this software

### Academic Use

This code is released in support of open science and reproducible research. Users are encouraged to:
- Validate results independently
- Understand the limitations of the methodology
- Use appropriate risk management in any practical applications
- Cite the original research when building upon this work

**By using this repository, you acknowledge that you have read, understood, and agree to this disclaimer.**

## 📜 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### MIT License Summary

```
MIT License

Copyright (c) 2025 Milad Kamali

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🌟 Star History

If you find this repository useful, please consider giving it a ⭐!

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/trading-tpl-msfe&type=Date)](https://star-history.com/#yourusername/trading-tpl-msfe&Date)

**Made with ❤️ for the Research Community**

If this work helps your research, please cite our paper and give us a ⭐!

## 📖 Citation

If you use this code or reference our work in your research, please cite:

```bibtex
@article{TPL+MSFE,
  title={Enhancing Automated Trading Systems Knowledge Discovery Through a Novel Fusion Framework in Predicting Stocks Explainable Turning Points},
  author={Milad Kamali Alamdari, Hassan Mehtari Taheri, Sarfaraz Hashemkhani Zolfani},
  journal={Financial Innovation},
  volume={XX},
  number={X},
  pages={XXX--XXX},
  year={2026},
  publisher={Springer},
  doi={10.1186/s40854-026-01021-9},
  url={https://doi.org/your-doi-link}
}
```
