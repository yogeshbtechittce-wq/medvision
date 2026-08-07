# Local Codebase Graph Map (Auto-generated fallback)

The following is a structural symbol map of the workspace files to assist in understanding dependencies and file connections:

- File: `test_scans\mri_test.jpg` (1 lines, Type: plaintext)
### File: `training\kaggle_train_pipeline.py` (python)
```python
// [Graphify Token-Saving Structure Map]
// Imports:
//   import os
//   import sys
//   import gc
//   import torch
//   import torch.nn as nn
//   import torch.optim as optim
//   import torchvision.transforms as T
//   import torchvision.models as models
//   import numpy as np
//   import pandas as pd
//   import monai
// Structure Definitions:
  class KaggleChestDataset(Dataset):
  class KaggleBrainDataset(Dataset):
  class KaggleEyeDataset(Dataset):
// ... [Detailed implementation body automatically hidden to save tokens]
```

- File: `frontend\firebase.json` (12 lines, Type: json)
### File: `training\train_chest.py` (python)
```python
// [Graphify Token-Saving Structure Map]
// Imports:
//   import os
//   import torch
//   import torch.nn as nn
//   import torch.optim as optim
//   import torchvision.transforms as T
//   import albumentations as A
//   import pandas as pd
//   import numpy as np
//   import torchxrayvision as xrv
// Structure Definitions:
  class ChestXrayDataset(Dataset):
// ... [Detailed implementation body automatically hidden to save tokens]
```

### File: `training\train_brain.py` (python)
```python
// [Graphify Token-Saving Structure Map]
// Imports:
//   import os
//   import torch
//   import torch.nn as nn
//   import torch.optim as optim
//   import torchvision.transforms as T
//   import torchvision.models as models
//   import pandas as pd
//   import numpy as np
//   import monai
// Structure Definitions:
  class BrainDataset(Dataset):
  class BrainSegmentationDataset(Dataset):
// ... [Detailed implementation body automatically hidden to save tokens]
```

### File: `training\train_all_models.py` (python)
```python
// [Graphify Token-Saving Structure Map]
// Imports:
//   import os
//   import sys
//   import gc
//   import time
//   import json
//   import shutil
//   import ast
//   import torch
//   import torch.nn as nn
//   import torch.optim as optim
//   import torchvision.transforms as T
//   import torchvision.models as models
//   import numpy as np
//   import pandas as pd
//   import numpy as np
// Structure Definitions:
  class ChestXrayDataset(Dataset):
  class BrainMRIDataset(Dataset):
  class EyeFundusDataset(Dataset):
// ... [Detailed implementation body automatically hidden to save tokens]
```

- File: `test_scans\test_download.jpg` (1 lines, Type: plaintext)
- File: `training\MedVision_Full_Training.ipynb` (556 lines, Type: json)
- File: `test_scans\test_brain.jpg` (1 lines, Type: plaintext)
- File: `frontend\.gitignore` (42 lines, Type: ignore)
- File: `training\kernel-metadata.json` (19 lines, Type: json)
- File: `frontend\.firebaserc` (6 lines, Type: plaintext)
### File: `training\kaggle_train_all.py` (python)
```python
// [Graphify Token-Saving Structure Map]
// Imports:
//   import os
//   import sys
//   import gc
//   import time
//   import ast
//   import torch
//   import torch.nn as nn
//   import torch.optim as optim
//   import torchvision.transforms as T
//   import torchvision.models as models
//   import numpy as np
//   import pandas as pd
// Structure Definitions:
  class ChestXrayDataset(Dataset):
  class BrainMRIDataset(Dataset):
  class EyeFundusDataset(Dataset):
// ... [Detailed implementation body automatically hidden to save tokens]
```

- File: `frontend\package-lock.json` (3243 lines, Type: json)
- File: `frontend\package.json` (29 lines, Type: json)
### File: `frontend\postcss.config.mjs` (javascript)
```javascript
// [Graphify Token-Saving Structure Map]
// (No primary class/function signatures detected, structure is simplified)
// ... [Detailed implementation body automatically hidden to save tokens]
```

- File: `frontend\tsconfig.tsbuildinfo` (1 lines, Type: json)
- File: `frontend\.firebase\hosting.b3V0.cache` (61 lines, Type: plaintext)
- File: `frontend\tsconfig.json` (28 lines, Type: jsonc)
- File: `frontend\README.md` (37 lines, Type: markdown)
- File: `frontend\public\file.svg` (1 lines, Type: xml)
- File: `frontend\public\globe.svg` (1 lines, Type: xml)
### File: `frontend\src\config.ts` (typescript)
```typescript
// [Graphify Token-Saving Structure Map]
// Structure Definitions:
  export const BACKEND_URL = "https://yogeshjio5770-medvision.hf.space"
// ... [Detailed implementation body automatically hidden to save tokens]
```

- File: `frontend\public\window.svg` (1 lines, Type: xml)
- File: `frontend\public\vercel.svg` (1 lines, Type: xml)
- File: `frontend\public\next.svg` (1 lines, Type: xml)
### File: `frontend\src\components\ProtectedRoute.tsx` (typescriptreact)
```typescriptreact
// [Graphify Token-Saving Structure Map]
// Imports:
//   import { useAuth } from "@/contexts/AuthContext";
//   import { useRouter, usePathname } from "next/navigation";
//   import { useEffect } from "react";
//   import { Activity } from "lucide-react";
// (No primary class/function signatures detected, structure is simplified)
// ... [Detailed implementation body automatically hidden to save tokens]
```

