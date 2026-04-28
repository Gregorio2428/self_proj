## Monorepo Apps

This repository contains two deployable apps:

- `salary-app/` - Salary Prediction Dashboard (Flask)
- `casino-app/` - Casino app (separate codebase/deployment target)

### Current deployment notes

- The salary dashboard source code lives in `salary-app/`.
- Add or move your casino source code into `casino-app/`.
- In Vercel, set each project root directory to its own folder to avoid cross-deploys.
