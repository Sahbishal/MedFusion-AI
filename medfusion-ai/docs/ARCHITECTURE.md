# MedFusion-Net architecture

```mermaid
flowchart TD
    A[De-identified image] --> B[Manual modality confirmation and basic validation]
    B --> C[224 x 224 RGB preprocessing]
    C --> D[Modality-specific adapter]
    D --> E[Shared backbone]
    E --> F1[Dilation 1]
    E --> F2[Dilation 2]
    E --> F3[Dilation 4]
    F1 --> G[Learned adaptive softmax weights]
    F2 --> G
    F3 --> G
    G --> H[Channel and spatial attention]
    H --> I[Modality-specific classifier]
    I --> J[Validation-calibrated confidence and abstention]
    I --> K[Grad-CAM overlay]
    J --> L[Authorized research record]
    K --> L
    L --> M[PDF and specialist review]
```

Input: B x 3 x 224 x 224. Adapter outputs 32 x 112 x 112. Shared backbone outputs 128 x 14 x 14. Three aligned dilated branches preserve spatial dimensions. Global average pooling creates three 128-dimensional summaries. Concatenate them with a learned 16-dimensional modality embedding; the gate maps 400 -> 64 -> 3. Softmax produces nonnegative weights summing to one per image. Fused features satisfy F = sum_i alpha_i F_i. Channel attention and spatial attention multiply the fused map; global pooling and one task-specific linear head yield logits. Group normalization avoids batch-statistic mixing among modalities.

Multi-task training alternates homogeneous modality batches; smaller datasets are oversampled by cycling their loaders. Class weighting uses the training split only. Cross entropy and AdamW update model weights. Validation macro F1 selects best checkpoint. Temperature scaling fits held-out validation logits; a conservative threshold searches for at least 10 accepted examples and at least 90% selective accuracy, otherwise abstains on all. This threshold is an experimental rule, not a medical safety guarantee. Test metrics are computed on separate held-out observations.

Grad-CAM uses gradients of the selected logit with respect to the final spatial feature map. Heatmap overlays are not lesion segmentations. Heatmaps may reflect confounding artifacts. Manual modality selection and basic image validation are not a validated OOD detector.

## Storage and API
```mermaid
erDiagram
    USERS ||--o{ ANALYSES : owns
    USERS ||--o{ AUDIT : performs
    USERS {
      string id PK
      string email
      string password_hash
      string role
    }
    ANALYSES {
      string id PK
      string owner FK
      string modality
      string status
      string result_json
      string review_json
    }
    AUDIT {
      string id PK
      string actor
      string action
      string target
    }
```
Images are stored locally outside static web assets and served only through authorization-checked routes. Account tokens are short-lived signed JWTs; password hashes use scrypt. No personal health metadata is requested. Deletion removes analysis and associated local images. Audit entries retain IDs only.

```mermaid
sequenceDiagram
    participant Browser
    participant API as FastAPI
    participant DB as Database
    participant Model as PyTorch
    Browser->>API: Authenticated image + modality
    API->>API: Validate and check evaluated checkpoint
    alt unavailable
      API-->>Browser: HTTP 503, no prediction
    else checkpoint present
      API->>Model: Preprocess and infer
      Model-->>API: Score, confidence, Grad-CAM
      API->>DB: Store authorized record
      API-->>Browser: Result and artifact references
    end
```
