# Dicionário de Dados — Camada Bronze (P04 V1.5)

- **Unidade de análise:** Vídeo por snapshot de coleta — chave composta `(video_id, collected_at)`.
- **Formato físico:** JSON UTF-8 no bucket `bronze` do RustFS.
- **Prefixo padrão:** `bronze/youtube/{recurso}/source={origem}/year=YYYY/month=MM/day=DD/run_id={run_id}/part-00001.json`.
- **Origem padrão:** `synthetic` (isolada de eventual `youtube_api`).

---

## 1. Recurso `videos` (semelhante a `videos.list`)

| Campo | Tipo lógico | Nulável | Uso em ML | Descrição e Regra de Negócio |
|---|---|---:|---|---|
| `video_id` | `string` | Não | Excluído (ID) | Identificador único do vídeo. Compõe chave de deduplicação `(video_id, collected_at)`. |
| `channel_id` | `string` | Não | Excluído (ID) | Identificador único do canal proprietário. Chave de junção com `channels`. |
| `title` | `string` | Não | Excluído | Título do vídeo em PT-BR. |
| `category_id` | `string` | Não | Metadado | Código de categoria (`28` Science & Technology, `27` Education). |
| `published_at` | `string` (ISO-8601 UTC) | Não | Base derivação | Instante UTC de publicação com precisão de microssegundos. |
| `collected_at` | `string` (ISO-8601 UTC) | Não | Excluído / Base | Instante UTC do snapshot de coleta com precisão de microssegundos. |
| `duration_seconds` | `int` | Sim | Base derivação | Duração em segundos. **Nunca usada sozinha para inferir Shorts.** |
| `view_count` | `int` | Sim | Base derivação | Visualizações no snapshot. Valores `< 0` são inválidos (rejeitados na Etapa 03); `0` produz `nulo` em divisões. |
| `like_count` | `int` | Sim | Base derivação | Curtidas no snapshot. |
| `comment_count` | `int` | Sim | Base derivação | Comentários no snapshot. |
| `is_live` | `bool` | Não | Filtro | `true` quando transmissão ao vivo confirmada por metadado confiável. |
| `is_short_confirmed` | `bool` | Não | Filtro | `true` somente quando classificação de Short é confiável. |
| `content_type_confidence` | `string` | Não | Governança | `confirmed` ou `unknown`. |
| `source` | `string` | Não | Partição | `synthetic` ou `youtube_api` (nunca misturar origens). |

---

## 2. Recurso `channels` (semelhante a `channels.list`)

| Campo | Tipo lógico | Descrição |
|---|---|---|
| `channel_id` | `string` | Identificador único do canal. |
| `title` | `string` | Nome do canal. |
| `country` | `string` | País (`BR`). |
| `default_language` | `string` | Idioma padrão (`pt-BR`). |
| `published_at` | `string` (UTC) | Data/hora de criação do canal. |
| `uploads_playlist_id` | `string` | ID da playlist de uploads descoberta via `channels.list`. |
| `subscriber_count` | `int` | Quantidade de inscritos no snapshot. |
| `video_count` | `int` | Quantidade de vídeos do canal. |
| `view_count` | `int` | Visualizações acumuladas do canal. |
| `source` | `string` | Origem isolada (`synthetic` ou `youtube_api`). |
| `collected_at` | `string` (UTC) | Timestamp UTC da coleta. |

---

## 3. Recursos `playlists`, `playlist_items` e `video_categories`

- **`playlists`:** `playlist_id`, `channel_id`, `title`, `item_count`, `source`, `collected_at`.
- **`playlist_items` (semelhante a `playlistItems.list`):** `playlist_item_id`, `playlist_id`, `channel_id`, `video_id`, `position`, `video_published_at`, `source`, `collected_at`.
- **`video_categories` (semelhante a `videoCategories.list`):** `category_id`, `title`, `assignable`, `source`, `collected_at`.

