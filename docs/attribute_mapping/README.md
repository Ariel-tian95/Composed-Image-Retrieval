# 属性映射表（文本侧 + 比较侧）

## 为什么需要这两张表

属性识别模块按 **iMaterialist 细粒度类别**输出（category 82 类、color 20 类、
sleeve_length 3 类、neckline 8 类、pattern 20 类），不做词表归并。

但"不归并分类器"不等于"不需要映射"，下游有两处绕不开：

1. **文本侧**：FashionIQ 的修改描述用的是另一套词（`navy`、`burgundy`、`cream`…），
   必须映射到模型能预测的类别，否则约束永远判为不满足。
2. **比较侧**：82 个类别做"保持类别"约束太严。
   `Dresses` 与 `Casual Dresses` 语义一致，逐字比较会误判成违反约束。

## 文件

| 文件 | 用途 |
|---|---|
| `text_synonyms.csv` | 修改描述里的词 → 模型类别 |
| `category_equivalence.csv` | 82 个类别 → 11 个家族，用于"保持类别"的比较 |

## text_synonyms.csv

**来源**：从 FashionIQ 验证集全部 **12,032 条修改描述**中统计得到的真实词频，
不是凭经验列的。`caption_hits` 就是该词在描述里出现的次数。

**字段**：

| 字段 | 含义 |
|---|---|
| `attribute` | color / pattern / sleeve_length / neckline |
| `surface_form` | 描述里出现的写法 |
| `target_class` | 映射到的模型类别；`PLAIN` 是特殊值，见下文 |
| `status` | `mapped` / `plain` / `unsupported` / `generic` / `modifier` |
| `caption_hits` | 在 12,032 条描述中的出现次数 |
| `note` | 说明 |

**status 的用法**：

- `mapped`：正常映射到某个具体类别
- `plain`：目标为 `PLAIN`，表示"应当没有任何图案类触发"
- `unsupported`：模型没有对应类别，**下游视为"无法评价"**，既不判满足也不判违反
- `generic`：语义太泛，不能确定具体取值，按"无法评价"处理
- `modifier`：是修饰词不是取值（如 `dark`），必须与后续颜色词组合后再解析

### 四个特殊目标值

| 目标值 | 含义 | 判定方式 |
|---|---|---|
| `PLAIN` | 纯色，没有任何图案 | pattern 头所有类别概率均低于阈值 |
| `ANY_PATTERN` | 有图案，不限定是哪一种 | pattern 头**至少一个**类别过阈值 |
| `ANY_MULTI` | 多彩 | 颜色头**至少两个**类别过阈值 |
| `ANY_SLEEVE` | 有袖（不区分长短） | sleeve 头预测不是 `Sleeveless` 即视为有袖 |

### 图案属性的两层设计

FashionIQ 描述里，泛称（print / graphic / logo / pattern，共 1,574 次）
比具体图案（floral / plaid / striped 等，约 900 次）更常见。所以 pattern 分两层：

- **L1 二元层**：`PLAIN` ↔ `ANY_PATTERN`，覆盖泛称和纯色，共 2,048 次
- **L2 细类层**：描述点名具体图案时（floral / plaid / striped…），用对应的具体类判定

两层同时存在：说 `graphic` 时只要"有图案"就算符合；说 `striped` 时必须命中 Stripes 才算符合。

## category_equivalence.csv

**来源**：对这 82 个类逐条人工归类，`note` 标注了需要团队确认的边界情况。

**11 个家族**及其规模：

| 家族 | 类数 |
|---|---:|
| top（上装） | 18 |
| pants（长裤） | 13 |
| underwear_sleep（内衣/睡衣/袜类） | 11 |
| dress（连衣裙） | 9 |
| outerwear（外套） | 8 |
| suit_set（套装/连体） | 6 |
| swim（泳装） | 5 |
| shorts（短裤） | 4 |
| skirt（半身裙） | 4 |
| sweater（针织衫） | 2 |
| other（舞蹈服/角色扮演，需人工确认） | 2 |

**用法**：判断"保持类别"时比较 `family` 而不是类别字符串。

## 已知缺口

`ANY_PATTERN` / `ANY_MULTI` / `ANY_SLEEVE` 三个父概念约定落地后，
原先"无法评价"的 1,800 余次需求基本都可判定。仍然无法评价的只剩：

| 属性 | 词 | 出现次数 | 原因 |
|---|---|---:|---|
| neckline | halter | 29 | iMaterialist 领口 11 类中没有 halter，也没有合适的父概念，**接受不判** |
| pattern | sequins / lace / mesh / ruffled / crochet | 约 140 | 属于工艺或材质，不属于图案；不应计入 pattern |

`sleeve_length` 方面已无缺口：七分袖、肘长袖统一按"有袖"处理。

### `ANY_SLEEVE` 的语义代价（必须写进报告）

按"七分袖算有袖"的口径处理时，**"要七分袖"和"要长袖"在判定上无法区分**——
两者都会接受任何有袖的候选。这是主动接受的简化，不是遗漏。

## 待团队确认

1. **`PLAIN` 约定**：模型没有"纯色"类，纯色图会表现为"没有任何 pattern 类过阈值"。
   下游是否接受这个兜底语义？
2. **sleeve 三类**：已确认只用 Long / Short / Sleeveless。
   `Strapless` 按无袖处理（1,432 条）；`Puff Sleeves`(270 条) 是袖型不是袖长，需成员 B 说明去向。
3. **材质纹理是否纳入评价**：当前倾向是"模型保留交付，但状态转移评价不启用"。
4. **`other` 家族里的 Dance Wear / Costumes & Cosplay**：可能是任意品类，需人工确认归类。
