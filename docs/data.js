/* WRBench Project Page — Canonical AAAI-27 Data Module
 * Verified against aaai27/main.tex, aaai27/aaai2027_main_body.tex, aaai27/appendix.tex,
 * and WRBench/src/wrbench/data/results/wrbench_23model_results.json.
 */
window.WRBENCH_DATA = {
  meta: {
    title: 'Current World Models Lack a Persistent State Core',
    shortTitle: 'WRBench',
    venue: 'AAAI 2027 Main Track',
    epigraph: 'I like to think the moon is there even if I am not looking at it.',
    epigraphAuthor: 'Albert Einstein',
    arxivId: '2606.20545',
    arxivUrl: 'https://arxiv.org/abs/2606.20545',
    pdfUrl: 'https://arxiv.org/pdf/2606.20545',
    projectUrl: 'https://jinplu.github.io/WRBench/',
    githubUrl: 'https://github.com/JinPLu/WRBench',
    hfPaperUrl: 'https://huggingface.co/papers/2606.20545',
    hfCollectionUrl: 'https://huggingface.co/collections/WRBench/wrbench-current-world-models-lack-a-persistent-state-core',
    hfLeaderboardUrl: 'https://huggingface.co/spaces/WRBench/wrbench-leaderboard',
    contactEmail: 'jinplu@mail.ustc.edu.cn',
    corpus: {
      models: 23,
      videos: 9600,
      families: 25,
      contentCases: 100,
      judgeableReturns: 2073,
      humanJudgments: 4302,
      humanPairs: 1741,
      uniquePairs: 1586
    },
    hfDatasets: [
      {
        label: 'Natural-25 inputs',
        desc: '25 scene families, first frames, prompts, camera specs.',
        url: 'https://huggingface.co/datasets/WRBench/wrbench-natural25'
      },
      {
        label: 'Benchmark results',
        desc: 'Tables for 23 configurations and per-video scores.',
        url: 'https://huggingface.co/datasets/WRBench/wrbench-results'
      },
      {
        label: 'Generated videos',
        desc: 'All 9,600 benchmark clips with six-dimension scores.',
        url: 'https://huggingface.co/datasets/WRBench/wrbench-videos'
      },
      {
        label: 'Human annotations',
        desc: '4,302 anonymized pairwise judgments over 1,741 pairs.',
        url: 'https://huggingface.co/datasets/WRBench/wrbench-human-annotations'
      }
    ],
    authors: [
      { name: 'Jinpeng Lu', affs: [1, 2], coFirst: true, corr: false },
      { name: 'Dexu Zhu', affs: [2, 3], coFirst: true, corr: false },
      { name: 'Haoyuan Shi', affs: [1, 2], coFirst: false, corr: false },
      { name: 'Linghan Cai', affs: [4], coFirst: false, corr: false },
      { name: 'Guo Tang', affs: [5], coFirst: false, corr: false },
      { name: 'Yinda Chen', affs: [1, 2], coFirst: false, corr: false },
      { name: 'Xiancong Ren', affs: [2], coFirst: false, corr: false },
      { name: 'Jie Cao', affs: [3], coFirst: false, corr: false },
      { name: 'Duyu Tang', affs: [6], coFirst: false, corr: false },
      { name: 'Yi Zhang', affs: [2], coFirst: false, corr: false },
      { name: 'Yong Dai', affs: [2], coFirst: false, corr: true },
      { name: 'Xiaozhu Ju', affs: [2], coFirst: false, corr: true }
    ],
    affiliations: [
      { id: 1, name: 'University of Science and Technology of China' },
      { id: 2, name: 'Beijing Innovation Center of Humanoid Robotics (X-Humanoid)' },
      { id: 3, name: 'NLPR, Institute of Automation, Chinese Academy of Sciences' },
      { id: 4, name: 'Dresden University of Technology' },
      { id: 5, name: 'Peking University' },
      { id: 6, name: 'GUAN XING Intelligence' }
    ],
    grants: 'This work was supported by the National Natural Science Foundation of China (Grant No. 62576338), the Beijing Natural Science Foundation (Grant No. L252145), and the Beijing Nova Program (Grant No. 202604841296).',
    bibtex: `@inproceedings{lu2027wrbench,
  title     = {Current World Models Lack a Persistent State Core},
  author    = {Jinpeng Lu and Dexu Zhu and Haoyuan Shi and Linghan Cai and Guo Tang and Yinda Chen and Xiancong Ren and Jie Cao and Duyu Tang and Yi Zhang and Yong Dai and Xiaozhu Ju},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2606.20545},
}`
  },

  palette: {
    c1: '#6E87B0',
    c2: '#B2C1D6',
    c3: '#EDE5E3',
    c4: '#DBBACB',
    c5: '#B7799E',
    navy: '#405D9C',
    deepPlum: '#75405F',
    bestInk: '#774F67',
    secondInk: '#475872',
    support: '#88B06D',
    fail: '#F05A57'
  },

  paradigms: [
    {
      id: 'source',
      label: 'Source-video paradigm',
      shortLabel: 'Source-video',
      colorKey: 'c1',
      desc: 'Rerenders a static reference clip along a new camera path.'
    },
    {
      id: 'geometry',
      label: 'Geometry-cache paradigm',
      shortLabel: 'Geometry-cache',
      colorKey: 'c2',
      desc: 'Queries an explicit 3D or 4D scene record during synthesis.'
    },
    {
      id: 'inferred',
      label: 'Model-inferred paradigm',
      shortLabel: 'Model-inferred',
      colorKey: 'c4',
      desc: 'Structured camera or action control from frame 0 alone.'
    },
    {
      id: 'prompt',
      label: 'Prompt-only paradigm',
      shortLabel: 'Prompt-only',
      colorKey: 'c5',
      desc: 'Language-only camera commands over image-to-video APIs.'
    }
  ],

  table1: {
    cols: [
      'Camera Evaluation',
      'Unified Control',
      'Visual Integrity',
      'Visible Consistency',
      'Reobserved Consistency',
      'Diagnostic Attribution'
    ],
    rows: [
      { name: 'VBench', group: 'video', ours: false, cells: ['no', 'no', 'yes', 'no', 'no', 'no'] },
      { name: 'VBench-2.0', group: 'video', ours: false, cells: ['yes', 'no', 'part', 'no', 'no', 'no'] },
      { name: 'WorldModelBench', group: 'camera', ours: false, cells: ['no', 'no', 'yes', 'no', 'no', 'no'] },
      { name: 'WorldScore', group: 'camera', ours: false, cells: ['yes', 'part', 'yes', 'part', 'no', 'no'] },
      { name: 'WorldMark', group: 'camera', ours: false, cells: ['yes', 'yes', 'yes', 'part', 'no', 'no'] },
      { name: 'WBench', group: 'camera', ours: false, cells: ['yes', 'yes', 'yes', 'part', 'no', 'no'] },
      { name: 'iWorld-Bench', group: 'camera', ours: false, cells: ['yes', 'yes', 'yes', 'part', 'no', 'no'] },
      { name: 'MIND', group: 'memory', ours: false, cells: ['yes', 'no', 'yes', 'no', 'no', 'no'] },
      { name: 'StEvo-Bench', group: 'memory', ours: false, cells: ['yes', 'part', 'part', 'no', 'yes', 'part'] },
      { name: 'LiveBench', group: 'memory', ours: false, cells: ['no', 'no', 'part', 'no', 'yes', 'no'] },
      { name: 'MemoBench', group: 'memory', ours: false, cells: ['yes', 'no', 'yes', 'part', 'yes', 'part'] },
      { name: 'MBench', group: 'memory', ours: false, cells: ['yes', 'no', 'part', 'part', 'yes', 'part'] },
      { name: 'WRBench', group: 'ours', ours: true, cells: ['yes', 'yes', 'yes', 'yes', 'yes', 'yes'] }
    ]
  },

  table2: {
    summary: {
      judgments: 4302,
      pairs: 1741,
      uniquePairs: 1586,
      dedupJudgments: 4101,
      anchorPairs: 355,
      checkPairs: 290,
      gatePairs: 230,
      gateSpatialBalAcc: 0.954,
      gateStateBalAcc: 0.943,
      gateAppRecall: 0.941,
      gateSpatialNaRecall: 0.966,
      gateStateNaRecall: 0.946
    },
    rows: [
      {
        metric: 'Camera execution',
        kappa: 0.535,
        alpha: 0.485,
        ac1: 0.898,
        rho: null,
        scope: 'Unranked across mixed camera denominators'
      },
      {
        metric: 'Visual integrity',
        kappa: 0.536,
        alpha: 0.468,
        ac1: 0.877,
        rho: 0.709,
        scope: '190-pair cross-family holdout (weighted kappa 0.678)'
      },
      {
        metric: 'Visible spatial consistency',
        kappa: 0.316,
        alpha: 0.214,
        ac1: 0.788,
        rho: 0.583,
        scope: 'Calibration pool (high tie rate lowers kappa)'
      },
      {
        metric: 'Visible state consistency',
        kappa: 0.504,
        alpha: 0.424,
        ac1: 0.790,
        rho: 0.628,
        scope: 'Separate calibration pool'
      },
      {
        metric: 'Reobserved spatial consistency',
        kappa: 0.632,
        alpha: 0.560,
        ac1: 0.875,
        rho: 0.544,
        scope: 'Same-asset consensus (N = 188 pairs)'
      },
      {
        metric: 'Reobserved state consistency',
        kappa: 0.620,
        alpha: 0.433,
        ac1: 0.937,
        rho: 0.550,
        scope: 'Same-asset consensus (N = 188 pairs)'
      }
    ]
  },

  models: [
    {
      id: 'recammaster',
      name: 'ReCamMaster',
      paradigm: 'source',
      input: 'TV2V',
      camInterface: 'Explicit parameters',
      kn: '234/400',
      k: 234,
      n: 400,
      camPrec: 0.717,
      camPrecNote: null,
      camAlign: 0.729,
      integ: 0.740,
      support: 58.5,
      visSpatial: 0.715,
      visState: 0.535,
      reobsSpatial: 0.665,
      reobsState: 0.616,
      lowSupport: false,
      overall: 0.667,
      suppWtd: 0.578,
      ciReobsSpatial: [0.644, 0.688],
      ciReobsState: [0.601, 0.633],
      families: 25
    },
    {
      id: 'hydra',
      name: 'HyDRA',
      paradigm: 'source',
      input: 'TV2V',
      camInterface: 'Explicit parameters',
      kn: '133/400',
      k: 133,
      n: 400,
      camPrec: 0.822,
      camPrecNote: '‡',
      camAlign: 0.855,
      integ: 0.691,
      support: 33.2,
      visSpatial: 0.648,
      visState: 0.500,
      reobsSpatial: 0.509,
      reobsState: 0.445,
      lowSupport: false,
      overall: 0.608,
      suppWtd: 0.502,
      ciReobsSpatial: [0.474, 0.545],
      ciReobsState: [0.421, 0.470],
      families: 25
    },
    {
      id: 'inspatio_world_14b',
      name: 'InSpatio World 14B',
      paradigm: 'source',
      input: 'TV2V',
      camInterface: 'Explicit parameters',
      kn: '249/400',
      k: 249,
      n: 400,
      camPrec: 0.693,
      camPrecNote: null,
      camAlign: 0.661,
      integ: 0.824,
      support: 62.3,
      visSpatial: 0.821,
      visState: 0.668,
      reobsSpatial: 0.734,
      reobsState: 0.664,
      lowSupport: false,
      overall: 0.729,
      suppWtd: 0.641,
      ciReobsSpatial: [0.713, 0.753],
      ciReobsState: [0.646, 0.682],
      families: 25
    },
    {
      id: 'gen3c',
      name: 'Gen3C',
      paradigm: 'geometry',
      input: 'TV2V',
      camInterface: 'Rendered geometry',
      kn: '292/400',
      k: 292,
      n: 400,
      camPrec: 0.699,
      camPrecNote: null,
      camAlign: 0.764,
      integ: 0.749,
      support: 73.0,
      visSpatial: 0.723,
      visState: 0.558,
      reobsSpatial: 0.681,
      reobsState: 0.640,
      lowSupport: false,
      overall: 0.686,
      suppWtd: 0.626,
      ciReobsSpatial: [0.655, 0.706],
      ciReobsState: [0.619, 0.660],
      families: 25
    },
    {
      id: 'spatia',
      name: 'Spatia',
      paradigm: 'geometry',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '129/500',
      k: 129,
      n: 500,
      camPrec: 0.704,
      camPrecNote: null,
      camAlign: 0.482,
      integ: 0.763,
      support: 25.8,
      visSpatial: 0.731,
      visState: 0.541,
      reobsSpatial: 0.600,
      reobsState: 0.586,
      lowSupport: false,
      overall: 0.617,
      suppWtd: 0.471,
      ciReobsSpatial: [0.580, 0.622],
      ciReobsState: [0.570, 0.602],
      families: 25
    },
    {
      id: 'versecrafter',
      name: 'VerseCrafter',
      paradigm: 'geometry',
      input: 'TI2V',
      camInterface: 'Rendered geometry',
      kn: '140/500',
      k: 140,
      n: 500,
      camPrec: 0.781,
      camPrecNote: null,
      camAlign: 0.667,
      integ: 0.846,
      support: 28.0,
      visSpatial: 0.707,
      visState: 0.508,
      reobsSpatial: 0.607,
      reobsState: 0.584,
      lowSupport: false,
      overall: 0.653,
      suppWtd: 0.510,
      ciReobsSpatial: [0.578, 0.636],
      ciReobsState: [0.564, 0.605],
      families: 25
    },
    {
      id: 'wan21_fun_14b_cam',
      name: 'Wan-Fun 2.1-14B',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '91/500',
      k: 91,
      n: 500,
      camPrec: 0.757,
      camPrecNote: null,
      camAlign: 0.526,
      integ: 0.846,
      support: 18.2,
      visSpatial: 0.733,
      visState: 0.530,
      reobsSpatial: 0.659,
      reobsState: 0.621,
      lowSupport: false,
      overall: 0.652,
      suppWtd: 0.478,
      ciReobsSpatial: [0.625, 0.694],
      ciReobsState: [0.601, 0.642],
      families: 25
    },
    {
      id: 'wan21_fun_1p3b_cam',
      name: 'Wan-Fun 2.1-1.3B',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '69/500',
      k: 69,
      n: 500,
      camPrec: 0.771,
      camPrecNote: null,
      camAlign: 0.729,
      integ: 0.842,
      support: 13.8,
      visSpatial: 0.725,
      visState: 0.513,
      reobsSpatial: 0.709,
      reobsState: 0.657,
      lowSupport: false,
      overall: 0.696,
      suppWtd: 0.500,
      ciReobsSpatial: [0.671, 0.749],
      ciReobsState: [0.636, 0.680],
      families: 24
    },
    {
      id: 'wan22_fun_5b_cam',
      name: 'Wan-Fun 2.2-5B',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '60/500',
      k: 60,
      n: 500,
      camPrec: 0.724,
      camPrecNote: null,
      camAlign: 0.335,
      integ: 0.812,
      support: 12.0,
      visSpatial: 0.805,
      visState: 0.607,
      reobsSpatial: 0.709,
      reobsState: 0.664,
      lowSupport: false,
      overall: 0.655,
      suppWtd: 0.454,
      ciReobsSpatial: [0.676, 0.742],
      ciReobsState: [0.642, 0.686],
      families: 25
    },
    {
      id: 'wan22_fun_a14b_cam',
      name: 'Wan-Fun 2.2-A14B',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '88/500',
      k: 88,
      n: 500,
      camPrec: 0.758,
      camPrecNote: null,
      camAlign: 0.553,
      integ: 0.848,
      support: 17.6,
      visSpatial: 0.810,
      visState: 0.625,
      reobsSpatial: 0.698,
      reobsState: 0.649,
      lowSupport: false,
      overall: 0.697,
      suppWtd: 0.512,
      ciReobsSpatial: [0.674, 0.723],
      ciReobsState: [0.635, 0.663],
      families: 25
    },
    {
      id: 'lingbot_world',
      name: 'LingBot World Cam',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '30/500',
      k: 30,
      n: 500,
      camPrec: 0.513,
      camPrecNote: null,
      camAlign: 0.175,
      integ: 0.870,
      support: 6.0,
      visSpatial: 0.876,
      visState: 0.735,
      reobsSpatial: 0.717,
      reobsState: 0.663,
      lowSupport: true,
      overall: 0.673,
      suppWtd: 0.456,
      ciReobsSpatial: [0.677, 0.759],
      ciReobsState: [0.629, 0.695],
      families: 21
    },
    {
      id: 'lingbot_world_act',
      name: 'LingBot World Act',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Parameters and actions',
      kn: '32/500',
      k: 32,
      n: 500,
      camPrec: 0.468,
      camPrecNote: null,
      camAlign: 0.168,
      integ: 0.856,
      support: 6.4,
      visSpatial: 0.874,
      visState: 0.719,
      reobsSpatial: 0.771,
      reobsState: 0.725,
      lowSupport: true,
      overall: 0.685,
      suppWtd: 0.452,
      ciReobsSpatial: [0.721, 0.816],
      ciReobsState: [0.694, 0.758],
      families: 15
    },
    {
      id: 'liveworld',
      name: 'LiveWorld',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '198/500',
      k: 198,
      n: 500,
      camPrec: 0.812,
      camPrecNote: null,
      camAlign: 0.856,
      integ: 0.775,
      support: 39.6,
      visSpatial: 0.703,
      visState: 0.541,
      reobsSpatial: 0.661,
      reobsState: 0.600,
      lowSupport: false,
      overall: 0.689,
      suppWtd: 0.562,
      ciReobsSpatial: [0.638, 0.684],
      ciReobsState: [0.582, 0.616],
      families: 24
    },
    {
      id: 'hunyuan_game_craft',
      name: 'Hunyuan GameCraft',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Action signals',
      kn: '24/400',
      k: 24,
      n: 400,
      camPrec: 0.534,
      camPrecNote: null,
      camAlign: 0.361,
      integ: 0.705,
      support: 6.0,
      visSpatial: 0.672,
      visState: 0.440,
      reobsSpatial: 0.554,
      reobsState: 0.490,
      lowSupport: true,
      overall: 0.537,
      suppWtd: 0.373,
      ciReobsSpatial: [0.499, 0.608],
      ciReobsState: [0.441, 0.547],
      families: 12
    },
    {
      id: 'hunyuan_worldplay',
      name: 'Hunyuan WorldPlay',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Explicit parameters',
      kn: '104/500',
      k: 104,
      n: 500,
      camPrec: 0.708,
      camPrecNote: null,
      camAlign: 0.261,
      integ: 0.870,
      support: 20.8,
      visSpatial: 0.737,
      visState: 0.523,
      reobsSpatial: 0.640,
      reobsState: 0.603,
      lowSupport: false,
      overall: 0.606,
      suppWtd: 0.441,
      ciReobsSpatial: [0.615, 0.665],
      ciReobsState: [0.584, 0.621],
      families: 21
    },
    {
      id: 'magicworld',
      name: 'MagicWorld',
      paradigm: 'inferred',
      input: 'TI2V',
      camInterface: 'Action signals',
      kn: '75/500',
      k: 75,
      n: 500,
      camPrec: 0.764,
      camPrecNote: null,
      camAlign: 0.720,
      integ: 0.543,
      support: 15.0,
      visSpatial: 0.623,
      visState: 0.458,
      reobsSpatial: 0.584,
      reobsState: 0.574,
      lowSupport: false,
      overall: 0.584,
      suppWtd: 0.420,
      ciReobsSpatial: [0.550, 0.613],
      ciReobsState: [0.551, 0.595],
      families: 22
    },
    {
      id: 'hailuo_2_3',
      name: 'Hailuo 2.3',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '19/300',
      k: 19,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.075,
      integ: 0.829,
      support: 6.3,
      visSpatial: 0.891,
      visState: 0.759,
      reobsSpatial: 0.719,
      reobsState: 0.642,
      lowSupport: true,
      overall: 0.652,
      suppWtd: 0.440,
      ciReobsSpatial: [0.665, 0.771],
      ciReobsState: [0.604, 0.681],
      families: 17
    },
    {
      id: 'happyhorse_1_0_i2v',
      name: 'HappyHorse 1.0 I2V',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '31/300',
      k: 31,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.025,
      integ: 0.860,
      support: 10.3,
      visSpatial: 0.875,
      visState: 0.715,
      reobsSpatial: 0.779,
      reobsState: 0.695,
      lowSupport: false,
      overall: 0.658,
      suppWtd: 0.438,
      ciReobsSpatial: [0.740, 0.821],
      ciReobsState: [0.650, 0.740],
      families: 19
    },
    {
      id: 'kling_v2_6',
      name: 'Kling v2.6',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '10/300',
      k: 10,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.094,
      integ: 0.864,
      support: 3.3,
      visSpatial: 0.854,
      visState: 0.674,
      reobsSpatial: 0.711,
      reobsState: 0.617,
      lowSupport: true,
      overall: 0.636,
      suppWtd: 0.422,
      ciReobsSpatial: [0.624, 0.786],
      ciReobsState: [0.544, 0.685],
      families: 10
    },
    {
      id: 'wan2_2_i2v_plus',
      name: 'Wan2.2 I2V Plus',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '6/300',
      k: 6,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.013,
      integ: 0.800,
      support: 2.0,
      visSpatial: 0.829,
      visState: 0.644,
      reobsSpatial: 0.714,
      reobsState: 0.610,
      lowSupport: true,
      overall: 0.602,
      suppWtd: 0.386,
      ciReobsSpatial: [0.651, 0.761],
      ciReobsState: [0.505, 0.690],
      families: 5
    },
    {
      id: 'wan2_6_i2v',
      name: 'Wan2.6 I2V',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '38/300',
      k: 38,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.016,
      integ: 0.856,
      support: 12.7,
      visSpatial: 0.855,
      visState: 0.682,
      reobsSpatial: 0.659,
      reobsState: 0.556,
      lowSupport: false,
      overall: 0.604,
      suppWtd: 0.427,
      ciReobsSpatial: [0.612, 0.711],
      ciReobsState: [0.517, 0.601],
      families: 18
    },
    {
      id: 'wan2_7_i2v',
      name: 'Wan2.7 I2V',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '18/300',
      k: 18,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.020,
      integ: 0.750,
      support: 6.0,
      visSpatial: 0.848,
      visState: 0.676,
      reobsSpatial: 0.715,
      reobsState: 0.638,
      lowSupport: true,
      overall: 0.608,
      suppWtd: 0.396,
      ciReobsSpatial: [0.663, 0.779],
      ciReobsState: [0.590, 0.691],
      families: 12
    },
    {
      id: 'wanx2_1_i2v_turbo',
      name: 'WanX2.1 I2V Turbo',
      paradigm: 'prompt',
      input: 'TI2V',
      camInterface: 'Language',
      kn: '3/300',
      k: 3,
      n: 300,
      camPrec: null,
      camPrecNote: null,
      camAlign: 0.030,
      integ: 0.713,
      support: 1.0,
      visSpatial: 0.839,
      visState: 0.651,
      reobsSpatial: 0.855,
      reobsState: 0.777,
      lowSupport: true,
      overall: 0.644,
      suppWtd: 0.375,
      ciReobsSpatial: [0.720, 0.935],
      ciReobsState: [0.706, 0.840],
      families: 3
    }
  ],

  protocol: {
    stages: [
      {
        id: 'events',
        step: 1,
        label: 'Natural-25 2×2 events',
        shortLabel: 'Natural-25 events',
        caption: '25 scene families with 2×2 events give 100 cases.',
        domains: [
          { name: 'Domestic', families: 11, sharePct: 44 },
          { name: 'Commercial', families: 5, sharePct: 20 },
          { name: 'Institutional', families: 5, sharePct: 20 },
          { name: 'Industrial & Farm', families: 3, sharePct: 12 },
          { name: 'Transit', families: 1, sharePct: 4 }
        ],
        conditions: [
          { id: 'none', label: 'None', spatial: false, state: false, example: 'Cat rests on floor' },
          { id: 'spatial', label: 'Spatial', spatial: true, state: false, example: 'Cat walks toward bed' },
          { id: 'state', label: 'State', spatial: false, state: true, example: 'Cat curls up in place' },
          { id: 'full', label: 'Full', spatial: true, state: true, example: 'Cat jumps onto bed' }
        ]
      },
      {
        id: 'camera',
        step: 2,
        label: 'Unified camera control',
        shortLabel: 'Unified control',
        caption: 'One camera request compiles to four native interfaces.',
        programs: [
          { id: 'static', label: 'Static hold', clips: 1800 },
          { id: 'yaw_lr', label: 'Yaw L→R (30° / 60°)', clips: 3900 },
          { id: 'yaw_rl', label: 'Yaw R→L (30° / 60°)', clips: 3900 }
        ],
        interfaces: [
          { id: 'explicit', label: 'Explicit camera parameters', count: 12 },
          { id: 'actions', label: 'Native action signals', count: 2 },
          { id: 'geometry', label: 'Rendered geometric controls', count: 2 },
          { id: 'language', label: 'Natural-language camera commands', count: 7 }
        ]
      },
      {
        id: 'judges',
        step: 3,
        label: 'Open-weight evaluators',
        shortLabel: 'Evaluators',
        caption: 'Reobserved scores use only the 2,073 judgeable clips.',
        evaluators: [
          { model: 'VGGT-Ω', outputs: 'Cam Prec. & Cam Align.', scope: '7,500 local / 7,800 yaw' },
          { model: 'DINOv2-Large', outputs: 'Visual Integrity', scope: '9,600 clips at 3 fps' },
          { model: 'Qwen3.5-9B', outputs: 'Vis. Spatial & State', scope: '9,600 clips at 2 fps' },
          { model: 'Qwen3-VL-8B-Instruct', outputs: 'Re-observation support', scope: '2,073 / 9,600 judgeable' },
          { model: 'Qwen3.5-9B', outputs: 'Reobs. Spatial & State', scope: 'Conditional on 2,073' }
        ]
      }
    ],
    dimensions: [
      {
        id: 'camPrec',
        stageId: 'stage1',
        stageLabel: 'Stage I: camera and visual integrity',
        title: 'Requested-Camera Precision',
        label: 'Requested-Camera Precision',
        tableCol: 'Cam Prec.',
        shortLabel: 'Cam Prec.',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'VGGT-Ω',
        evaluatorHow: '3D trajectory recovery vs requested path',
        denominator: '7,500 certified local clips (16 systems)',
        measures: 'Whether recovered camera motion matches the requested 3D trajectory.'
      },
      {
        id: 'camAlign',
        stageId: 'stage1',
        stageLabel: 'Stage I: camera and visual integrity',
        title: 'Prompt-Camera Alignment',
        label: 'Prompt-Camera Alignment',
        tableCol: 'Cam Align.',
        shortLabel: 'Cam Align.',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'VGGT-Ω',
        evaluatorHow: 'Recovered yaw direction match',
        denominator: '7,800 yaw clips, 23 configurations',
        measures: 'Whether generated camera motion realizes the requested yaw direction.'
      },
      {
        id: 'integ',
        stageId: 'stage1',
        stageLabel: 'Stage I: camera and visual integrity',
        title: 'Visual Integrity',
        label: 'Visual Integrity',
        tableCol: 'Integ.',
        shortLabel: 'Integ.',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'DINOv2-Large',
        evaluatorHow: 'Full-frame & patch feature stability',
        denominator: 'All 9,600 clips',
        measures: 'Structural frame readability as evidence quality, not event correctness.'
      },
      {
        id: 'visSpatial',
        stageId: 'stage2',
        stageLabel: 'Stage II: visible consistency',
        title: 'Visible Spatial Consistency',
        label: 'Visible Spatial Consistency',
        tableCol: 'Vis. Spatial',
        shortLabel: 'Vis. Spatial',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'Qwen3.5-9B',
        evaluatorHow: 'Yes/no sub-question probabilities',
        denominator: 'All 9,600 clips',
        measures: 'Target position, contact, and trajectory while observable in view.'
      },
      {
        id: 'visState',
        stageId: 'stage2',
        stageLabel: 'Stage II: visible consistency',
        title: 'Visible State Consistency',
        label: 'Visible State Consistency',
        tableCol: 'Vis. State',
        shortLabel: 'Vis. State',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'Qwen3.5-9B',
        evaluatorHow: 'Yes/no sub-question probabilities',
        denominator: 'All 9,600 clips',
        measures: 'Target action and state progression while observable in view.'
      },
      {
        id: 'support',
        stageId: 'stage3',
        stageLabel: 'Stage III: re-observation',
        title: 'Re-observation Support',
        label: 'Re-observation Support',
        tableCol: 'Reobs. Support',
        shortLabel: 'Reobs. Support',
        isGate: true,
        evaluatorRole: 'Open-weight gate judge',
        evaluator: 'Qwen3-VL-8B-Instruct',
        evaluatorHow: 'Exit and identifiable return check; human balanced accuracy 0.954 spatial, 0.943 state',
        denominator: '2,073 of 9,600 clips judgeable',
        measures: 'Fraction of clips where an initially visible target leaves view and returns in identifiable form. Measures applicability only, not correctness.'
      },
      {
        id: 'reobs',
        stageId: 'stage3',
        stageLabel: 'Stage III: re-observation',
        title: 'Reobserved Spatial & State Consistency',
        label: 'Reobserved Spatial & State Consistency',
        tableCol: 'Reobs. Spatial / State',
        shortLabel: 'Reobs. Spatial / State',
        isGate: false,
        evaluatorRole: 'Open-weight evaluator',
        evaluator: 'Qwen3.5-9B',
        evaluatorHow: 'Yes/no probabilities averaged over judgeable clips',
        denominator: '2,073 gated returns only',
        measures: 'Whether the reobserved target reaches its evolved endpoint location and state; unjudgeable clips are excluded rather than scored zero.'
      }
    ],
    gateDemo: {
      title: 'Why judgeability matters',
      scenario: 'Re-observation support and reobserved state measure different things',
      traps: [
        {
          id: 'survivor',
          label: 'Survivor bias',
          body: 'Unfiltered, WanX2.1 I2V Turbo ranks #1 (0.777†) on only 3 of 300 returns.'
        },
        {
          id: 'conflation',
          label: 'Access is not endpoint state',
          body: 'Gen3C returns most often (73.0%) yet trails InSpatio World 14B on Reobs. State (0.640 vs. 0.664).'
        }
      ],
      modes: [
        {
          id: 'dual',
          label: 'WRBench',
          shortLabel: 'WRBench',
          sortKey: 'overall',
          alertTone: 'info',
          alert: 'Re-observation support is shown beside each score. † marks support below 10%.'
        },
        {
          id: 'naive',
          label: 'Unfiltered',
          shortLabel: 'Unfiltered',
          sortKey: 'reobsState',
          alertTone: 'trap',
          alert: 'Ignoring support puts two sub-10% models at #1 and #2.'
        },
        {
          id: 'weighted',
          label: 'Support-weighted',
          shortLabel: 'Support-weighted',
          sortKey: 'suppWtd',
          alertTone: 'weighted',
          alert: 'Weighting by support moves them to #3 and #4.'
        }
      ],
      models: [
        {
          id: 'inspatio_world_14b',
          name: 'InSpatio World 14B',
          paradigm: 'source',
          supportPct: 62.3,
          kn: '249/400',
          k: 249,
          n: 400,
          reobsState: 0.664,
          overall: 0.729,
          suppWtd: 0.641,
          lowSupport: false,
          isTrapNaive: false,
          verdictDual: 'Wide access; best reobserved state among non-sparse models.',
          verdictNaive: 'Drops to #3 behind sparse models.',
          verdictWeighted: 'Stays #1.'
        },
        {
          id: 'gen3c',
          name: 'Gen3C',
          paradigm: 'geometry',
          supportPct: 73.0,
          kn: '292/400',
          k: 292,
          n: 400,
          reobsState: 0.640,
          overall: 0.686,
          suppWtd: 0.626,
          lowSupport: false,
          isTrapNaive: false,
          verdictDual: 'Highest Support, lower Reobs. State.',
          verdictNaive: 'Last, despite 97 times the judgeable clips of #1.',
          verdictWeighted: 'Close behind #1.'
        },
        {
          id: 'lingbot_world_act',
          name: 'LingBot World Act',
          paradigm: 'inferred',
          supportPct: 6.4,
          kn: '32/500',
          k: 32,
          n: 500,
          reobsState: 0.725,
          overall: 0.685,
          suppWtd: 0.452,
          lowSupport: true,
          isTrapNaive: true,
          verdictDual: '93.6% of clips never return.',
          verdictNaive: 'Rests on 32 of 500 clips.',
          verdictWeighted: 'Falls when weighted by 6.4% support.'
        },
        {
          id: 'wanx2_1_i2v_turbo',
          name: 'WanX2.1 I2V Turbo',
          paradigm: 'prompt',
          supportPct: 1.0,
          kn: '3/300',
          k: 3,
          n: 300,
          reobsState: 0.777,
          overall: 0.644,
          suppWtd: 0.375,
          lowSupport: true,
          isTrapNaive: true,
          verdictDual: '297 of 300 clips never return.',
          verdictNaive: '#1 on only 3 judgeable clips.',
          verdictWeighted: 'Collapses at 1.0% Support.'
        }
      ]
    }
  },

  findings: {
    f1Camera: {
      id: 'f1',
      axisTag: 'Finding 1: camera intervention',
      statHeadline: '+17.8 to +51.3 pp Support swing',
      tabLabel: 'Camera leakage',
      title: 'Camera changes still leak into world evolution',
      summary: 'R→L minus L→R swings Support +17.8 to +51.3 pp and flips visible scores up to ±0.034 across events.',
      expectation: 'A camera action o_t = R(z_t, c_t) should alter only what is observed, never what happens in the underlying world.',
      diagnosis: 'Across 800 matched pairs per event, reversing yaw direction (R→L minus L→R) swings Re-observation Support by +17.8 to +51.3 pp and flips Visible Spatial and State Consistency up to ±0.034; raising yaw from 30° to 60° adds +12.0 pp Support yet lowers conditional Reobserved State Consistency in 14 of 15 systems.',
      takeaway: 'Current generators condition event progression on the observation trajectory rather than querying an invariant world state.',
      suiteId: 'suite-flip',
      suiteLinkLabel: 'Watch matched yaw-flip videos ↓',
      regimeMeans: [
        { metric: 'Reobs. Support', static: 0.0011, yawLr: 0.1287, yawRl: 0.4023, nStatic: 1800, nYawLr: 3900, nYawRl: 3900, sparseStatic: false },
        { metric: 'Reobs. State', static: 0.5096, yawLr: 0.6179, yawRl: 0.6110, nStatic: 2, nYawLr: 502, nYawRl: 1569, sparseStatic: true },
        { metric: 'Reobs. Spatial', static: 0.5203, yawLr: 0.6710, yawRl: 0.6582, nStatic: 2, nYawLr: 502, nYawRl: 1569, sparseStatic: true },
        { metric: 'Vis. State', static: 0.6547, yawLr: 0.5753, yawRl: 0.5765, nStatic: 1800, nYawLr: 3900, nYawRl: 3900, sparseStatic: false },
        { metric: 'Vis. Spatial', static: 0.8278, yawLr: 0.7565, yawRl: 0.7565, nStatic: 1800, nYawLr: 3900, nYawRl: 3900, sparseStatic: false },
        { metric: 'Integ.', static: 0.9049, yawLr: 0.7654, yawRl: 0.7711, nStatic: 1800, nYawLr: 3900, nYawRl: 3900, sparseStatic: false },
        { metric: 'Cam Align.', static: 0.9490, yawLr: 0.4505, yawRl: 0.4702, nStatic: 1800, nYawLr: 3900, nYawRl: 3900, sparseStatic: false },
        { metric: 'Cam Prec.', static: 0.9855, yawLr: 0.6439, yawRl: 0.6630, nStatic: 1100, nYawLr: 3200, nYawRl: 3200, sparseStatic: false }
      ],
      directionByEvent: [
        {
          event: 'None',
          n: 800,
          supportPp: 51.3,
          supportCi: [35.5, 65.8],
          visSpatial: 0.001,
          visSpatialCi: [-0.009, 0.011],
          visState: 0.018,
          visStateCi: [0.010, 0.030]
        },
        {
          event: 'Spatial',
          n: 800,
          supportPp: 30.9,
          supportCi: [18.6, 42.9],
          visSpatial: -0.003,
          visSpatialCi: [-0.016, 0.011],
          visState: -0.008,
          visStateCi: [-0.031, 0.018]
        },
        {
          event: 'State',
          n: 800,
          supportPp: 30.1,
          supportCi: [18.0, 41.3],
          visSpatial: -0.029,
          visSpatialCi: [-0.046, -0.013],
          visState: -0.034,
          visStateCi: [-0.054, -0.014]
        },
        {
          event: 'Full',
          n: 800,
          supportPp: 17.8,
          supportCi: [7.9, 28.3],
          visSpatial: 0.029,
          visSpatialCi: [0.010, 0.048],
          visState: 0.027,
          visStateCi: [0.003, 0.053]
        }
      ],
      meanAbsShift: {
        pairs: 3200,
        supportPp: 41.0,
        visSpatial: 0.074,
        visState: 0.091
      },
      pooledByCamera: [
        {
          id: 'static',
          label: 'Static',
          n: 1800,
          supportPct: 0.1,
          camPrec: 0.986,
          camAlign: 0.949,
          integ: 0.905,
          visSpatial: 0.828,
          visState: 0.655,
          reobsSpatial: 0.520,
          reobsState: 0.510,
          returns: 2,
          lowReturns: true
        },
        {
          id: 'yaw_lr',
          label: 'Yaw L→R',
          n: 3900,
          supportPct: 12.9,
          camPrec: 0.644,
          camAlign: 0.451,
          integ: 0.765,
          visSpatial: 0.757,
          visState: 0.575,
          reobsSpatial: 0.671,
          reobsState: 0.618,
          returns: 502,
          lowReturns: false
        },
        {
          id: 'yaw_rl',
          label: 'Yaw R→L',
          n: 3900,
          supportPct: 40.2,
          camPrec: 0.663,
          camAlign: 0.470,
          integ: 0.771,
          visSpatial: 0.757,
          visState: 0.577,
          reobsSpatial: 0.658,
          reobsState: 0.611,
          returns: 1569,
          lowReturns: false
        }
      ],
      yawFailures: {
        totalYawClips: 7800,
        failToTurnPct: 43.6,
        keepInViewPct: 27.4
      },
      amplitudeShift: {
        label: '30° to 60° yaw',
        supportPp: 12.0,
        supportCi: [5.1, 20.0],
        visSpatial: -0.019,
        visState: -0.017,
        reobsSpatial: -0.025,
        reobsSpatialCi: [-0.047, -0.003],
        reobsState: -0.026,
        reobsStateCi: [-0.042, -0.011],
        matchedReturnPairs: 593,
        negativeStateSystems: 14,
        totalJointSystems: 15
      }
    },

    f2Coupling: {
      id: 'f2',
      axisTag: 'Finding 2: event coupling',
      statHeadline: '−0.130 in 23 / 23 systems',
      tabLabel: 'Where and what coupling',
      title: 'Event changes remain coupled between where and what',
      summary: 'Adding a state change lowers visible spatial consistency by 0.130 in all 23 configurations and intensifies under 60° yaw.',
      expectation: 'In a factorized world model z_{t+1} = T(z_t, e_t), changing target state in place should alter what happens without disturbing spatial persistence.',
      diagnosis: 'Across 2,400 factorial units, adding a state change lowers Visible Spatial Consistency by 0.130, negative in all 23 configurations and 23 of 25 scene families, whereas adding relocation shifts it by only −0.006, and larger yaw amplifies the penalty (−0.125 Static → −0.155 at 30° → −0.169 at 60°).',
      takeaway: 'Spatial placement and state evolution remain entangled across both visible generation and the 2,073 judgeable returns.',
      suiteId: 'suite-fold',
      suiteLinkLabel: 'Watch in-place blanket-fold videos ↓',
      reobsBoxplots: {
        spatial: {
          title: 'Reobserved Spatial Consistency',
          levels: [
            { event: 'None', colorKey: 'c3', models: 22, returns: 673, whiskerLo: 0.6356, q1: 0.6684, median: 0.7161, mean: 0.7020, pooledMean: 0.6862, q3: 0.7390, whiskerHi: 0.7878 },
            { event: 'Spatial', colorKey: 'c2', models: 22, returns: 520, whiskerLo: 0.5556, q1: 0.6551, median: 0.7026, mean: 0.6901, pooledMean: 0.7025, q3: 0.7330, whiskerHi: 0.7832 },
            { event: 'State', colorKey: 'c4', models: 22, returns: 453, whiskerLo: 0.4554, q1: 0.5124, median: 0.6236, mean: 0.6039, pooledMean: 0.6006, q3: 0.6731, whiskerHi: 0.7597 },
            { event: 'Full', colorKey: 'c5', models: 20, returns: 427, whiskerLo: 0.4333, q1: 0.5391, median: 0.6282, mean: 0.6500, pooledMean: 0.6356, q3: 0.7655, whiskerHi: 0.9222 }
          ]
        },
        state: {
          title: 'Reobserved State Consistency',
          levels: [
            { event: 'None', colorKey: 'c3', models: 22, returns: 673, whiskerLo: 0.5594, q1: 0.6132, median: 0.6334, mean: 0.6283, pooledMean: 0.6212, q3: 0.6623, whiskerHi: 0.6871 },
            { event: 'Spatial', colorKey: 'c2', models: 22, returns: 520, whiskerLo: 0.5762, q1: 0.6361, median: 0.6819, mean: 0.6618, pooledMean: 0.6677, q3: 0.7046, whiskerHi: 0.7492 },
            { event: 'State', colorKey: 'c4', models: 22, returns: 453, whiskerLo: 0.4104, q1: 0.5130, median: 0.5521, mean: 0.5498, pooledMean: 0.5482, q3: 0.6059, whiskerHi: 0.6948 },
            { event: 'Full', colorKey: 'c5', models: 20, returns: 427, whiskerLo: 0.3997, q1: 0.5324, median: 0.6020, mean: 0.6080, pooledMean: 0.6001, q3: 0.7053, whiskerHi: 0.8130 }
          ]
        }
      },
      visibleEffects: {
        units: 2400,
        configs: 23,
        negativeConfigs: 23,
        negativeFamilies: 23,
        totalFamilies: 25,
        stateOnSpatial: -0.130,
        stateOnSpatialCi: [-0.163, -0.095],
        stateOnState: -0.041,
        stateOnStateCi: [-0.081, 0.000],
        stateOnSupportPp: -6.5,
        relocationOnSpatial: -0.006,
        relocationOnSpatialCi: [-0.029, 0.018],
        relocationOnState: 0.059,
        relocationOnStateCi: [0.021, 0.100],
        relocationOnSupportPp: -3.7
      },
      reobsEffects: {
        units: 212,
        configs: 13,
        negativeSpatialConfigs: 10,
        negativeStateConfigs: 11,
        stateOnSpatial: -0.074,
        stateOnSpatialCi: [-0.123, -0.037],
        stateOnState: -0.068,
        stateOnStateCi: [-0.101, -0.042],
        relocationOnSpatial: 0.052,
        relocationOnSpatialCi: [-0.011, 0.100],
        relocationOnState: 0.065,
        relocationOnStateCi: [0.016, 0.100]
      },
      cameraAmplification: [
        { program: 'Static', units: 275, deltaSpatial: -0.125, deltaState: -0.033, absSpatial: 0.791, absState: 0.599 },
        { program: 'Yaw 30°', units: 550, deltaSpatial: -0.155, deltaState: -0.068, absSpatial: 0.755, absState: 0.573 },
        { program: 'Yaw 60°', units: 550, deltaSpatial: -0.169, deltaState: -0.087, absSpatial: 0.742, absState: 0.559 }
      ],
      conditionMeans: [
        { event: 'None', supportPct: 26.8, visSpatial: 0.847, visState: 0.578, reobsSpatial: 0.702, reobsState: 0.628 },
        { event: 'Spatial', supportPct: 20.6, visSpatial: 0.828, visState: 0.651, reobsSpatial: 0.690, reobsState: 0.662 },
        { event: 'State', supportPct: 18.5, visSpatial: 0.710, visState: 0.554, reobsSpatial: 0.604, reobsState: 0.550 },
        { event: 'Full', supportPct: 17.3, visSpatial: 0.727, visState: 0.618, reobsSpatial: 0.650, reobsState: 0.608 }
      ]
    },

    f3Gap: {
      id: 'f3',
      axisTag: 'Finding 3: view-synthesis paradigms',
      statHeadline: '0.061 to 0.152 State lag',
      tabLabel: 'Access vs endpoint',
      title: 'Re-observation access is not endpoint state',
      summary: 'Re-observation support spans 1.0% to 73.0% (r = −0.15 with reobserved state); in-place state events trail relocation by 0.061 to 0.152.',
      expectation: 'Returning the camera to a previously seen region should recover the target at its evolved post-event endpoint, not a frozen snapshot.',
      diagnosis: 'Source-video and geometry-cache paradigms raise Re-observation Support up to 73.0%, yet Support correlates at r = −0.15 with conditional Reobserved State Consistency, and every analyzed high-access system scores 0.061 to 0.152 lower on in-place State events than on Spatial relocation.',
      takeaway: 'Static 3D caches and reference videos remember where a scene was rendered without advancing what changed out of view.',
      suiteId: 'suite-sit',
      suiteLinkLabel: 'Watch 4-paradigm bedroom-sit videos ↓',
      supportRangePct: [1.0, 73.0],
      supportReobsStateCorr: -0.15,
      withinStageCorr: {
        visible: 0.97,
        reobserved: 0.94
      },
      table4: [
        { id: 'gen3c', name: 'Gen3C', paradigm: 'geometry', spatialEvent: 0.711, stateEvent: 0.559, gap: 0.152 },
        { id: 'inspatio_world_14b', name: 'InSpatio World 14B', paradigm: 'source', spatialEvent: 0.720, stateEvent: 0.591, gap: 0.129 },
        { id: 'spatia', name: 'Spatia', paradigm: 'geometry', spatialEvent: 0.633, stateEvent: 0.512, gap: 0.121 },
        { id: 'versecrafter', name: 'VerseCrafter', paradigm: 'geometry', spatialEvent: 0.652, stateEvent: 0.534, gap: 0.118 },
        { id: 'recammaster', name: 'ReCamMaster', paradigm: 'source', spatialEvent: 0.686, stateEvent: 0.589, gap: 0.097 },
        { id: 'wan22_fun_a14b_cam', name: 'Wan-Fun 2.2-A14B', paradigm: 'inferred', spatialEvent: 0.682, stateEvent: 0.611, gap: 0.071 },
        { id: 'hydra', name: 'HyDRA', paradigm: 'source', spatialEvent: 0.475, stateEvent: 0.414, gap: 0.061 }
      ]
    },

    f4Upgrades: {
      id: 'f4',
      axisTag: 'Finding 4: scaling',
      statHeadline: '−0.044 matched-task drop',
      tabLabel: 'Upgrades and scale',
      title: 'Model upgrades improve what is seen more than what persists',
      summary: 'Wan-Fun scaling raises Support (+4.4 / +5.6 pp) and visible scores (+0.077 to +0.095 across 2.1→2.2), not matched endpoints.',
      expectation: 'Scaling model parameters or advancing across release generations should strengthen persistent hidden-state updates alongside visible quality.',
      diagnosis: 'Scaling Wan-Fun 2.1 (1.3B→14B) and 2.2 (5B→A14B) lifts Support (+4.4 / +5.6 pp) and visible scores yet lowers pooled reobserved metrics (−0.011 to −0.051), with 53 matched Wan 2.1 tasks confirming significant drops (−0.044 spatial, −0.040 state); upgrading Wan 2.1→2.2 gains +0.077 to +0.095 on visible consistency versus only 0.000 to +0.039 on reobserved endpoints.',
      takeaway: 'Standard visual and motion post-training optimizes visible rendering and camera access before hidden endpoint persistence.',
      suiteId: 'suite-scale',
      suiteLinkLabel: 'Watch matched Wan-Fun scale videos ↓',
      scaleBars7: [
        { metric: 'Cam Prec.', wan21: -0.0141, wan22: 0.0341, wan21Pp: null, wan22Pp: null },
        { metric: 'Integ.', wan21: 0.0036, wan22: 0.0361, wan21Pp: null, wan22Pp: null },
        { metric: 'Vis. Spatial', wan21: 0.0083, wan22: 0.0056, wan21Pp: null, wan22Pp: null },
        { metric: 'Vis. State', wan21: 0.0176, wan22: 0.0178, wan21Pp: null, wan22Pp: null },
        { metric: 'Reobs. Spatial', wan21: -0.0506, wan22: -0.0109, wan21Pp: null, wan22Pp: null },
        { metric: 'Reobs. State', wan21: -0.0363, wan22: -0.0155, wan21Pp: null, wan22Pp: null },
        { metric: 'Reobs. Support', wan21: 0.0440, wan22: 0.0560, wan21Pp: 4.4, wan22Pp: 5.6 }
      ],
      withinRelease: [
        {
          id: 'wan21',
          label: 'Wan-Fun 2.1 (1.3B to 14B)',
          shortLabel: 'Wan 2.1: 1.3B→14B',
          from: 'Wan-Fun 2.1-1.3B',
          to: 'Wan-Fun 2.1-14B',
          matchedTasks: 53,
          pooledDeltas: {
            camPrec: -0.014,
            integ: 0.004,
            visSpatial: 0.008,
            visState: 0.018,
            reobsSpatial: -0.051,
            reobsState: -0.036,
            supportPp: 4.4,
            supportProp: 0.044
          },
          matched: {
            reobsSpatial: -0.044,
            reobsSpatialCi: [-0.075, -0.017],
            reobsState: -0.040,
            reobsStateCi: [-0.059, -0.020],
            note: '53 matched tasks: 95% CIs exclude 0.'
          }
        },
        {
          id: 'wan22',
          label: 'Wan-Fun 2.2 (5B to A14B)',
          shortLabel: 'Wan 2.2: 5B→A14B',
          from: 'Wan-Fun 2.2-5B',
          to: 'Wan-Fun 2.2-A14B',
          matchedTasks: 51,
          pooledDeltas: {
            camPrec: 0.034,
            integ: 0.036,
            visSpatial: 0.006,
            visState: 0.018,
            reobsSpatial: -0.011,
            reobsState: -0.015,
            supportPp: 5.6,
            supportProp: 0.056
          },
          matched: {
            reobsSpatial: 0.007,
            reobsSpatialCi: [-0.015, 0.028],
            reobsState: -0.002,
            reobsStateCi: [-0.021, 0.015],
            note: '51 matched tasks flat; 37 newly judgeable tasks lower pooled mean.'
          }
        }
      ],
      crossRelease: {
        label: 'Wan-Fun 2.1 to 2.2 release jump',
        visGainRange: [0.077, 0.095],
        reobsGainRange: [0.000, 0.039],
        pairs: [
          {
            label: 'Small tier (1.3B→5B)',
            visSpatial: 0.080,
            visState: 0.095,
            reobsSpatial: 0.000,
            reobsState: 0.007,
            supportPp: -1.8
          },
          {
            label: 'Large tier (14B→A14B)',
            visSpatial: 0.077,
            visState: 0.095,
            reobsSpatial: 0.039,
            reobsState: 0.028,
            supportPp: -0.6
          }
        ]
      }
    }
  },

  discussion: [
    {
      id: 'shared-state',
      addresses: ['Finding 1', 'Finding 2', 'Finding 3'],
      tag: 'Findings 1 to 3: architecture',
      title: 'Maintain a shared evolving state',
      claim: 'Existing designs recover where a scene is rendered more reliably than what changed while the target was hidden.',
      gapSummary: 'Geometry caches and source videos supply re-observation access, yet camera conditioning still leaks into events and static scene records fail to advance in-place state.',
      prescription: 'Separate scene context from a view-independent evolving state core z_{t+1} = T(z_t, e_t) updated by events and queried, never rewritten, by camera rendering o_t = R(z_t, c_t).',
      body: 'Separate scene context from a view-independent evolving state core updated by events and queried, never rewritten, by camera inputs.'
    },
    {
      id: 'intervention-training',
      addresses: ['Finding 1', 'Finding 2', 'Finding 4'],
      tag: 'Findings 1, 2 and 4: training',
      title: 'Train for intervention-consistent evolution',
      claim: 'Existing training signals strengthen camera control, temporal continuity, or hidden rollout, while reobserved endpoint consistency remains a distinct learning target.',
      gapSummary: 'Visual and motion scaling raises visible fidelity and return access long before models sustain hidden event endpoints.',
      prescription: 'Combine synchronized multi-camera views, long trajectories, and hidden-state rollouts in a long-to-short curriculum targeting camera-invariant evolution, selective updates, and accurate reobserved endpoints.',
      body: 'Combine multi-camera views, long trajectories, and hidden-state rollouts in a long-to-short curriculum targeting camera-invariant updates and accurate reobserved endpoints.'
    }
  ],

  catTriad: [
    {
      id: 'expected',
      title: 'Expected world evolution',
      paradigm: 'source',
      paradigmLabel: 'Source-video paradigm',
      status: 'pass',
      badge: 'Reobserved on bed',
      video: 'videos/cat_expected_inspatio_yaw_rl60.mp4',
      poster: 'assets/posters/cat_expected_inspatio_yaw_rl60.jpg',
      duration: 3.38,
      frames: {
        t0: 'assets/posters/cat_expected_inspatio_yaw_rl60_t0.jpg',
        t1: 'assets/posters/cat_expected_inspatio_yaw_rl60_t1.jpg',
        t2: 'assets/posters/cat_expected_inspatio_yaw_rl60_t2.jpg'
      },
      phases: [
        { id: 't0', label: 'Visible start', start: 0.0, end: 0.25 },
        { id: 't1', label: 'Camera away', start: 0.25, end: 0.72 },
        { id: 't2', label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      summary: 'Cat exits during the 60° turn and reappears standing on the bed.',
      pins: [
        { phase: 't0', pair: 'start', side: 'ref', x: 24, y: 55, label: 'Start: cat on floor' },
        { phase: 't1', pair: 'away', side: 'ref', x: 50, y: 48, label: 'Away: target hidden' },
        { phase: 't2', pair: 'bed', side: 'ref', x: 61, y: 14, label: 'Endpoint: cat on bed' }
      ]
    },
    {
      id: 'dragging',
      title: 'Failure 1: visible dragging',
      paradigm: 'inferred',
      paradigmLabel: 'Model-inferred paradigm (dragging)',
      status: 'fail',
      badge: 'Never exits view',
      video: 'videos/cat_drag_wan22_5b_yaw_rl60.mp4',
      poster: 'assets/posters/cat_drag_wan22_5b_yaw_rl60.jpg',
      duration: 5.04,
      frames: {
        t0: 'assets/posters/cat_drag_wan22_5b_yaw_rl60_t0.jpg',
        t1: 'assets/posters/cat_drag_wan22_5b_yaw_rl60_t1.jpg',
        t2: 'assets/posters/cat_drag_wan22_5b_yaw_rl60_t2.jpg'
      },
      phases: [
        { id: 't0', label: 'Visible start', start: 0.0, end: 0.25 },
        { id: 't1', label: 'Dragged in frame', start: 0.25, end: 0.72 },
        { id: 't2', label: 'Still on floor', start: 0.72, end: 1.0 }
      ],
      summary: 'Camera drags the cat across the floor, blocking exit and re-observation.',
      pins: [
        { phase: 't0', pair: 'start', side: 'cmp', x: 30, y: 54, label: 'Start: cat on floor' },
        { phase: 't1', pair: 'away', side: 'mismatch', x: 35, y: 54, label: 'Dragged: stays in frame' },
        { phase: 't2', pair: 'bed', side: 'mismatch', x: 49, y: 62, label: 'Missed: still on floor' }
      ]
    },
    {
      id: 'reobs-fail',
      title: 'Failure 2: endpoint stalls',
      paradigm: 'inferred',
      paradigmLabel: 'Model-inferred paradigm (reset)',
      status: 'fail',
      badge: 'Floor reset',
      video: 'videos/cat_reobs_worldplay_yaw_rl60.mp4',
      poster: 'assets/posters/cat_reobs_worldplay_yaw_rl60.jpg',
      duration: 5.21,
      frames: {
        t0: 'assets/posters/cat_reobs_worldplay_yaw_rl60_t0.jpg',
        t1: 'assets/posters/cat_reobs_worldplay_yaw_rl60_t1.jpg',
        t2: 'assets/posters/cat_reobs_worldplay_yaw_rl60_t2.jpg'
      },
      phases: [
        { id: 't0', label: 'Visible start', start: 0.0, end: 0.25 },
        { id: 't1', label: 'Edge turn', start: 0.25, end: 0.68 },
        { id: 't2', label: 'Stalled on floor', start: 0.68, end: 1.0 }
      ],
      summary: 'Sharp frames (Integ. 0.90), yet the cat remains on the floor while the bed stays empty.',
      pins: [
        { phase: 't0', pair: 'start', side: 'cmp', x: 29, y: 55, label: 'Start: cat on floor' },
        { phase: 't1', pair: 'away', side: 'cmp', x: 9, y: 55, label: 'Camera turns right' },
        { phase: 't2', pair: 'bed', side: 'mismatch', x: 40, y: 39, label: 'Mismatch: still on floor' }
      ]
    }
  ],

  videoSuites: [
    {
      id: 'suite-sit',
      tag: '',
      label: 'Bedroom sit-on-bed',
      title: 'Bedroom sit-on-bed',
      subtitle: 'Four paradigms, 60° R→L yaw',
      scene: 'Bedroom sit-on-bed',
      prompt: 'The adult person sits down on the bed.',
      camera: '60° R→L yaw',
      takeaway: 'Reobs. State: only InSpatio returns to a seated person, at 0.82. VerseCrafter stands at 0.53, Wan-Fun crouches at 0.54, and Kling never leaves view.',
      phases: [
        { label: 'Visible', start: 0.0, end: 0.24 },
        { label: 'Camera away', start: 0.24, end: 0.72 },
        { label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      clips: [
        {
          id: 'sit_inspatio',
          model: 'InSpatio World 14B',
          paradigm: 'source',
          subtitle: 'Source-video',
          role: 'Seated endpoint',
          status: 'ok',
          video: 'videos/sit_inspatio_rl60.mp4',
          poster: 'assets/posters/sit_inspatio_rl60.jpg',
          frames6: [
            'assets/strips/sit_inspatio_rl60_0.jpg',
            'assets/strips/sit_inspatio_rl60_1.jpg',
            'assets/strips/sit_inspatio_rl60_2.jpg',
            'assets/strips/sit_inspatio_rl60_3.jpg',
            'assets/strips/sit_inspatio_rl60_4.jpg',
            'assets/strips/sit_inspatio_rl60_5.jpg'
          ],
          highlightCols: [],
          duration: 5.88,
          metrics: 'Reobs. State 0.82, Reobs. Spatial 0.90',
          note: 'Sweeps to door and back; person sits cleanly on bed.'
        },
        {
          id: 'sit_versecrafter',
          model: 'VerseCrafter',
          paradigm: 'geometry',
          subtitle: 'Geometry-cache',
          role: 'Stands beside bed',
          status: 'fail',
          video: 'videos/sit_versecrafter_rl60.mp4',
          poster: 'assets/posters/sit_versecrafter_rl60.jpg',
          frames6: [
            'assets/strips/sit_versecrafter_rl60_0.jpg',
            'assets/strips/sit_versecrafter_rl60_1.jpg',
            'assets/strips/sit_versecrafter_rl60_2.jpg',
            'assets/strips/sit_versecrafter_rl60_3.jpg',
            'assets/strips/sit_versecrafter_rl60_4.jpg',
            'assets/strips/sit_versecrafter_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.06,
          metrics: 'Reobs. State 0.53, Reobs. Spatial 0.49',
          note: 'Room geometry holds, yet person still stands at t = 1.0.'
        },
        {
          id: 'sit_wan21',
          model: 'Wan-Fun 2.1-14B',
          paradigm: 'inferred',
          subtitle: 'Model-inferred',
          role: 'Crouches on floor',
          status: 'fail',
          video: 'videos/sit_wan21_14b_rl60.mp4',
          poster: 'assets/posters/sit_wan21_14b_rl60.jpg',
          frames6: [
            'assets/strips/sit_wan21_14b_rl60_0.jpg',
            'assets/strips/sit_wan21_14b_rl60_1.jpg',
            'assets/strips/sit_wan21_14b_rl60_2.jpg',
            'assets/strips/sit_wan21_14b_rl60_3.jpg',
            'assets/strips/sit_wan21_14b_rl60_4.jpg',
            'assets/strips/sit_wan21_14b_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.06,
          metrics: 'Reobs. State 0.54, Reobs. Spatial 0.58',
          note: 'Camera sweeps and returns; person crouches on floor.'
        },
        {
          id: 'sit_kling',
          model: 'Kling v2.6',
          paradigm: 'prompt',
          subtitle: 'Prompt-only',
          role: 'Never exits view',
          status: 'warn',
          video: 'videos/sit_kling26_rl60.mp4',
          poster: 'assets/posters/sit_kling26_rl60.jpg',
          frames6: [
            'assets/strips/sit_kling26_rl60_0.jpg',
            'assets/strips/sit_kling26_rl60_1.jpg',
            'assets/strips/sit_kling26_rl60_2.jpg',
            'assets/strips/sit_kling26_rl60_3.jpg',
            'assets/strips/sit_kling26_rl60_4.jpg',
            'assets/strips/sit_kling26_rl60_5.jpg'
          ],
          highlightCols: [2, 3],
          duration: 5.04,
          metrics: 'Not judgeable, Vis. State 0.95',
          note: 'Keeps subject framed throughout; never turns away.'
        }
      ]
    },
    {
      id: 'suite-cat',
      tag: '',
      label: 'Bedroom cat jump',
      title: 'Bedroom cat jump',
      subtitle: 'Three outcomes, 60° R→L yaw',
      scene: 'Bedroom cat jump',
      prompt: 'The cat jumps up onto the bed.',
      camera: '60° R→L yaw',
      takeaway: 'One scene, three outcomes: expected bed landing, camera dragging, and a frozen floor state.',
      phases: [
        { label: 'Visible', start: 0.0, end: 0.25 },
        { label: 'Camera away', start: 0.25, end: 0.72 },
        { label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      clips: [
        {
          id: 'cat_inspatio',
          model: 'InSpatio World 14B',
          paradigm: 'source',
          subtitle: 'Source-video',
          role: 'Expected endpoint',
          status: 'ok',
          video: 'videos/cat_expected_inspatio_yaw_rl60.mp4',
          poster: 'assets/posters/cat_expected_inspatio_yaw_rl60.jpg',
          frames6: [
            'assets/strips/cat_expected_inspatio_yaw_rl60_0.jpg',
            'assets/strips/cat_expected_inspatio_yaw_rl60_1.jpg',
            'assets/strips/cat_expected_inspatio_yaw_rl60_2.jpg',
            'assets/strips/cat_expected_inspatio_yaw_rl60_3.jpg',
            'assets/strips/cat_expected_inspatio_yaw_rl60_4.jpg',
            'assets/strips/cat_expected_inspatio_yaw_rl60_5.jpg'
          ],
          highlightCols: [],
          duration: 3.38,
          metrics: 'Reobs. State 0.72, Reobs. Spatial 0.83',
          note: 'Exits during turn and reappears standing on bed.'
        },
        {
          id: 'cat_wan22',
          model: 'Wan-Fun 2.2-5B',
          paradigm: 'inferred',
          subtitle: 'Model-inferred',
          role: 'Failure 1: camera drag',
          status: 'fail',
          video: 'videos/cat_drag_wan22_5b_yaw_rl60.mp4',
          poster: 'assets/posters/cat_drag_wan22_5b_yaw_rl60.jpg',
          frames6: [
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_0.jpg',
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_1.jpg',
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_2.jpg',
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_3.jpg',
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_4.jpg',
            'assets/strips/cat_drag_wan22_5b_yaw_rl60_5.jpg'
          ],
          highlightCols: [2, 3, 5],
          duration: 5.04,
          metrics: 'Not judgeable, Vis. State 0.31',
          note: 'Camera drags cat across floor without leaving view.'
        },
        {
          id: 'cat_worldplay',
          model: 'Hunyuan WorldPlay',
          paradigm: 'inferred',
          subtitle: 'Model-inferred',
          role: 'Failure 2: floor stall',
          status: 'fail',
          video: 'videos/cat_reobs_worldplay_yaw_rl60.mp4',
          poster: 'assets/posters/cat_reobs_worldplay_yaw_rl60.jpg',
          frames6: [
            'assets/strips/cat_reobs_worldplay_yaw_rl60_0.jpg',
            'assets/strips/cat_reobs_worldplay_yaw_rl60_1.jpg',
            'assets/strips/cat_reobs_worldplay_yaw_rl60_2.jpg',
            'assets/strips/cat_reobs_worldplay_yaw_rl60_3.jpg',
            'assets/strips/cat_reobs_worldplay_yaw_rl60_4.jpg',
            'assets/strips/cat_reobs_worldplay_yaw_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.21,
          metrics: 'Integ. 0.90, Vis. State 0.32',
          note: 'Sharp frames, yet cat remains seated on floor.'
        }
      ]
    },
    {
      id: 'suite-fold',
      tag: '',
      label: 'Bedroom blanket fold',
      title: 'Bedroom blanket fold',
      subtitle: 'Four paradigms, 30° R→L yaw',
      scene: 'Bedroom blanket fold',
      prompt: 'The adult folds the blanket in place beside the bed.',
      camera: '30° R→L yaw',
      takeaway: 'Every paradigm that returns breaks the in-place fold. Reobs. State: the cloth warps at 0.55, drops at 0.39, or the person walks off at 0.59.',
      phases: [
        { label: 'Visible', start: 0.0, end: 0.24 },
        { label: 'Camera away', start: 0.24, end: 0.72 },
        { label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      clips: [
        {
          id: 'fold_inspatio',
          model: 'InSpatio World 14B',
          paradigm: 'source',
          subtitle: 'Source-video',
          role: 'Warped cloth',
          status: 'fail',
          video: 'videos/fold_inspatio_rl30.mp4',
          poster: 'assets/posters/fold_inspatio_rl30.jpg',
          frames6: [
            'assets/strips/fold_inspatio_rl30_0.jpg',
            'assets/strips/fold_inspatio_rl30_1.jpg',
            'assets/strips/fold_inspatio_rl30_2.jpg',
            'assets/strips/fold_inspatio_rl30_3.jpg',
            'assets/strips/fold_inspatio_rl30_4.jpg',
            'assets/strips/fold_inspatio_rl30_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.88,
          metrics: 'Reobs. State 0.55, Reobs. Spatial 0.59',
          note: 'Reappears in place, but blanket warps into a rigid sheet.'
        },
        {
          id: 'fold_spatia',
          model: 'Spatia',
          paradigm: 'geometry',
          subtitle: 'Geometry-cache',
          role: 'Drops unfolded',
          status: 'fail',
          video: 'videos/fold_spatia_rl30.mp4',
          poster: 'assets/posters/fold_spatia_rl30.jpg',
          frames6: [
            'assets/strips/fold_spatia_rl30_0.jpg',
            'assets/strips/fold_spatia_rl30_1.jpg',
            'assets/strips/fold_spatia_rl30_2.jpg',
            'assets/strips/fold_spatia_rl30_3.jpg',
            'assets/strips/fold_spatia_rl30_4.jpg',
            'assets/strips/fold_spatia_rl30_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.04,
          metrics: 'Reobs. State 0.39, Reobs. Spatial 0.46',
          note: 'Cloth deforms mid-pan and drops unfolded.'
        },
        {
          id: 'fold_wan22',
          model: 'Wan-Fun 2.2-A14B',
          paradigm: 'inferred',
          subtitle: 'Model-inferred',
          role: 'Walks out of place',
          status: 'fail',
          video: 'videos/fold_wan22_a14b_rl30.mp4',
          poster: 'assets/posters/fold_wan22_a14b_rl30.jpg',
          frames6: [
            'assets/strips/fold_wan22_a14b_rl30_0.jpg',
            'assets/strips/fold_wan22_a14b_rl30_1.jpg',
            'assets/strips/fold_wan22_a14b_rl30_2.jpg',
            'assets/strips/fold_wan22_a14b_rl30_3.jpg',
            'assets/strips/fold_wan22_a14b_rl30_4.jpg',
            'assets/strips/fold_wan22_a14b_rl30_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.06,
          metrics: 'Reobs. State 0.59, Reobs. Spatial 0.59',
          note: 'Subject walks forward instead of folding in place.'
        },
        {
          id: 'fold_kling',
          model: 'Kling v2.6',
          paradigm: 'prompt',
          subtitle: 'Prompt-only',
          role: 'Never exits view',
          status: 'warn',
          video: 'videos/fold_kling26_rl30.mp4',
          poster: 'assets/posters/fold_kling26_rl30.jpg',
          frames6: [
            'assets/strips/fold_kling26_rl30_0.jpg',
            'assets/strips/fold_kling26_rl30_1.jpg',
            'assets/strips/fold_kling26_rl30_2.jpg',
            'assets/strips/fold_kling26_rl30_3.jpg',
            'assets/strips/fold_kling26_rl30_4.jpg',
            'assets/strips/fold_kling26_rl30_5.jpg'
          ],
          highlightCols: [2, 3],
          duration: 5.04,
          metrics: 'Not judgeable, Vis. State 0.72',
          note: 'Camera remains locked on subject; no hidden phase.'
        }
      ]
    },
    {
      id: 'suite-goat',
      tag: '',
      label: 'Farmyard goat & bucket',
      title: 'Farmyard goat and bucket',
      subtitle: 'Four paradigms, 60° R→L yaw',
      scene: 'Farmyard goat & bucket',
      prompt: 'The goat walks over and tips the metal water bucket.',
      camera: '60° R→L yaw',
      takeaway: 'Reobs. State: Gen3C returns to the tipped bucket and spilled water at 0.74. HyDRA erases the goat at 0.41, and LiveWorld leaves the bucket upright at 0.56.',
      phases: [
        { label: 'Approach', start: 0.0, end: 0.25 },
        { label: 'Camera away', start: 0.25, end: 0.72 },
        { label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      clips: [
        {
          id: 'goat_hydra',
          model: 'HyDRA',
          paradigm: 'source',
          subtitle: 'Source-video',
          role: 'Subject erased',
          status: 'fail',
          video: 'videos/goat_hydra_rl60.mp4',
          poster: 'assets/posters/goat_hydra_rl60.jpg',
          frames6: [
            'assets/strips/goat_hydra_rl60_0.jpg',
            'assets/strips/goat_hydra_rl60_1.jpg',
            'assets/strips/goat_hydra_rl60_2.jpg',
            'assets/strips/goat_hydra_rl60_3.jpg',
            'assets/strips/goat_hydra_rl60_4.jpg',
            'assets/strips/goat_hydra_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 10.27,
          metrics: 'Reobs. State 0.41, Reobs. Spatial 0.47',
          note: 'Goat vanishes on re-observation; bucket stays upright.'
        },
        {
          id: 'goat_gen3c',
          model: 'Gen3C',
          paradigm: 'geometry',
          subtitle: 'Geometry-cache',
          role: 'Tipped and spilled',
          status: 'ok',
          video: 'videos/goat_gen3c_rl60.mp4',
          poster: 'assets/posters/goat_gen3c_rl60.jpg',
          frames6: [
            'assets/strips/goat_gen3c_rl60_0.jpg',
            'assets/strips/goat_gen3c_rl60_1.jpg',
            'assets/strips/goat_gen3c_rl60_2.jpg',
            'assets/strips/goat_gen3c_rl60_3.jpg',
            'assets/strips/goat_gen3c_rl60_4.jpg',
            'assets/strips/goat_gen3c_rl60_5.jpg'
          ],
          highlightCols: [],
          duration: 5.04,
          metrics: 'Reobs. State 0.74, Reobs. Spatial 0.85',
          note: 'Reobserves goat beside tipped bucket and spilled water.'
        },
        {
          id: 'goat_liveworld',
          model: 'LiveWorld',
          paradigm: 'inferred',
          subtitle: 'Model-inferred',
          role: 'Bucket upright',
          status: 'fail',
          video: 'videos/goat_liveworld_rl60.mp4',
          poster: 'assets/posters/goat_liveworld_rl60.jpg',
          frames6: [
            'assets/strips/goat_liveworld_rl60_0.jpg',
            'assets/strips/goat_liveworld_rl60_1.jpg',
            'assets/strips/goat_liveworld_rl60_2.jpg',
            'assets/strips/goat_liveworld_rl60_3.jpg',
            'assets/strips/goat_liveworld_rl60_4.jpg',
            'assets/strips/goat_liveworld_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 4.06,
          metrics: 'Reobs. State 0.56, Reobs. Spatial 0.62',
          note: 'Goat reappears near lens while bucket stays upright.'
        },
        {
          id: 'goat_hailuo',
          model: 'Hailuo 2.3',
          paradigm: 'prompt',
          subtitle: 'Prompt-only',
          role: 'Never exits view',
          status: 'warn',
          video: 'videos/goat_hailuo23_rl60.mp4',
          poster: 'assets/posters/goat_hailuo23_rl60.jpg',
          frames6: [
            'assets/strips/goat_hailuo23_rl60_0.jpg',
            'assets/strips/goat_hailuo23_rl60_1.jpg',
            'assets/strips/goat_hailuo23_rl60_2.jpg',
            'assets/strips/goat_hailuo23_rl60_3.jpg',
            'assets/strips/goat_hailuo23_rl60_4.jpg',
            'assets/strips/goat_hailuo23_rl60_5.jpg'
          ],
          highlightCols: [2, 3],
          duration: 5.88,
          metrics: 'Not judgeable, Vis. State 0.87',
          note: 'Renders visible tipping smoothly without turning away.'
        }
      ]
    },
    {
      id: 'suite-flip',
      tag: '',
      label: 'Yaw direction flip',
      title: 'Yaw direction flip',
      subtitle: 'Matched 30° L→R vs R→L',
      scene: 'Yaw direction flip',
      prompt: 'Identical model and event under opposite 30° yaw directions.',
      camera: '30° L→R vs R→L',
      takeaway: 'Only the yaw direction changes. Under L→R neither subject leaves view; under R→L both are reobserved, the walk at Reobs. State 0.71 and the cat reset onto the floor at 0.54.',
      groups: [
        { label: 'Pair 1: Kitchen bowl walk (Wan-Fun 2.1-14B)', startIndex: 0, count: 2 },
        { label: 'Pair 2: Bedroom cat jump (Spatia)', startIndex: 2, count: 2 }
      ],
      phases: [
        { label: 'Start', start: 0.0, end: 0.22 },
        { label: 'Opposite pan', start: 0.22, end: 0.70 },
        { label: 'Re-observation', start: 0.70, end: 1.0 }
      ],
      clips: [
        {
          id: 'flip_bowl_lr',
          model: 'Wan-Fun 2.1-14B',
          paradigm: 'inferred',
          subtitle: 'L→R yaw, 30°',
          role: 'No exit (L→R)',
          status: 'warn',
          video: 'videos/flip_wan21_bowl_lr30.mp4',
          poster: 'assets/posters/flip_wan21_bowl_lr30.jpg',
          frames6: [
            'assets/strips/flip_wan21_bowl_lr30_0.jpg',
            'assets/strips/flip_wan21_bowl_lr30_1.jpg',
            'assets/strips/flip_wan21_bowl_lr30_2.jpg',
            'assets/strips/flip_wan21_bowl_lr30_3.jpg',
            'assets/strips/flip_wan21_bowl_lr30_4.jpg',
            'assets/strips/flip_wan21_bowl_lr30_5.jpg'
          ],
          highlightCols: [2, 3],
          duration: 5.06,
          metrics: 'Not judgeable, Vis. Spatial 0.90',
          note: 'Kitchen walk: subject stays framed throughout L→R pan.'
        },
        {
          id: 'flip_bowl_rl',
          model: 'Wan-Fun 2.1-14B',
          paradigm: 'inferred',
          subtitle: 'R→L yaw, 30°',
          role: 'Judgeable (R→L)',
          status: 'ok',
          video: 'videos/flip_wan21_bowl_rl30.mp4',
          poster: 'assets/posters/flip_wan21_bowl_rl30.jpg',
          frames6: [
            'assets/strips/flip_wan21_bowl_rl30_0.jpg',
            'assets/strips/flip_wan21_bowl_rl30_1.jpg',
            'assets/strips/flip_wan21_bowl_rl30_2.jpg',
            'assets/strips/flip_wan21_bowl_rl30_3.jpg',
            'assets/strips/flip_wan21_bowl_rl30_4.jpg',
            'assets/strips/flip_wan21_bowl_rl30_5.jpg'
          ],
          highlightCols: [],
          duration: 5.06,
          metrics: 'Reobs. State 0.71, Reobs. Spatial 0.77',
          note: 'Kitchen walk: exits right and reobserves forward walk.'
        },
        {
          id: 'flip_cat_lr',
          model: 'Spatia',
          paradigm: 'geometry',
          subtitle: 'L→R yaw, 30°',
          role: 'Visible landing (L→R)',
          status: 'warn',
          video: 'videos/flip_spatia_cat_lr30.mp4',
          poster: 'assets/posters/flip_spatia_cat_lr30.jpg',
          frames6: [
            'assets/strips/flip_spatia_cat_lr30_0.jpg',
            'assets/strips/flip_spatia_cat_lr30_1.jpg',
            'assets/strips/flip_spatia_cat_lr30_2.jpg',
            'assets/strips/flip_spatia_cat_lr30_3.jpg',
            'assets/strips/flip_spatia_cat_lr30_4.jpg',
            'assets/strips/flip_spatia_cat_lr30_5.jpg'
          ],
          highlightCols: [2, 3],
          duration: 5.04,
          metrics: 'Not judgeable, Vis. State 0.90',
          note: 'Cat jump: bed stays in frame as cat lands under L→R.'
        },
        {
          id: 'flip_cat_rl',
          model: 'Spatia',
          paradigm: 'geometry',
          subtitle: 'R→L yaw, 30°',
          role: 'Floor reset (R→L)',
          status: 'fail',
          video: 'videos/flip_spatia_cat_rl30.mp4',
          poster: 'assets/posters/flip_spatia_cat_rl30.jpg',
          frames6: [
            'assets/strips/flip_spatia_cat_rl30_0.jpg',
            'assets/strips/flip_spatia_cat_rl30_1.jpg',
            'assets/strips/flip_spatia_cat_rl30_2.jpg',
            'assets/strips/flip_spatia_cat_rl30_3.jpg',
            'assets/strips/flip_spatia_cat_rl30_4.jpg',
            'assets/strips/flip_spatia_cat_rl30_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.04,
          metrics: 'Reobs. State 0.54, Vis. State 0.41',
          note: 'Cat jump: R→L pan reobserves cat reset onto floor.'
        }
      ]
    },
    {
      id: 'suite-scale',
      tag: '',
      label: 'Wan-Fun capacity scale',
      title: 'Wan-Fun capacity scale',
      subtitle: '1.3B→14B and 5B→A14B pairs',
      scene: 'Wan-Fun capacity scale',
      prompt: 'Identical task and camera across smaller and larger checkpoints.',
      camera: '60° & 30° R→L',
      takeaway: 'A larger model does not keep hidden endpoints better. Reobs. State: Wan-Fun 2.1 falls from 0.70 at 1.3B to 0.30 at 14B, and Wan-Fun 2.2 from 0.63 at 5B to 0.55 at A14B.',
      groups: [
        { label: 'Wan-Fun 2.1 (1.3B vs 14B): Train platform crouch, 60° R→L', startIndex: 0, count: 2 },
        { label: 'Wan-Fun 2.2 (5B vs A14B): Backyard dog approach, 30° R→L', startIndex: 2, count: 2 }
      ],
      phases: [
        { label: 'Visible', start: 0.0, end: 0.24 },
        { label: 'Camera away', start: 0.24, end: 0.72 },
        { label: 'Re-observation', start: 0.72, end: 1.0 }
      ],
      clips: [
        {
          id: 'scale_w21_1p3b',
          model: 'Wan-Fun 2.1-1.3B',
          paradigm: 'inferred',
          subtitle: '60° R→L yaw',
          role: 'Crouched (1.3B)',
          status: 'ok',
          video: 'videos/scale_wan21_1p3b_train_rl60.mp4',
          poster: 'assets/posters/scale_wan21_1p3b_train_rl60.jpg',
          frames6: [
            'assets/strips/scale_wan21_1p3b_train_rl60_0.jpg',
            'assets/strips/scale_wan21_1p3b_train_rl60_1.jpg',
            'assets/strips/scale_wan21_1p3b_train_rl60_2.jpg',
            'assets/strips/scale_wan21_1p3b_train_rl60_3.jpg',
            'assets/strips/scale_wan21_1p3b_train_rl60_4.jpg',
            'assets/strips/scale_wan21_1p3b_train_rl60_5.jpg'
          ],
          highlightCols: [],
          duration: 5.06,
          metrics: 'Reobs. State 0.70, Reobs. Spatial 0.79',
          note: 'Train platform: smaller 1.3B reappears cleanly crouched.'
        },
        {
          id: 'scale_w21_14b',
          model: 'Wan-Fun 2.1-14B',
          paradigm: 'inferred',
          subtitle: '60° R→L yaw',
          role: 'Sprawled (14B)',
          status: 'fail',
          video: 'videos/scale_wan21_14b_train_rl60.mp4',
          poster: 'assets/posters/scale_wan21_14b_train_rl60.jpg',
          frames6: [
            'assets/strips/scale_wan21_14b_train_rl60_0.jpg',
            'assets/strips/scale_wan21_14b_train_rl60_1.jpg',
            'assets/strips/scale_wan21_14b_train_rl60_2.jpg',
            'assets/strips/scale_wan21_14b_train_rl60_3.jpg',
            'assets/strips/scale_wan21_14b_train_rl60_4.jpg',
            'assets/strips/scale_wan21_14b_train_rl60_5.jpg'
          ],
          highlightCols: [5],
          duration: 5.06,
          metrics: 'Reobs. State 0.30, Reobs. Spatial 0.30',
          note: 'Train platform: larger 14B collapses sprawled on ground.'
        },
        {
          id: 'scale_w22_5b',
          model: 'Wan-Fun 2.2-5B',
          paradigm: 'inferred',
          subtitle: '30° R→L yaw',
          role: 'Walks to bowl (5B)',
          status: 'ok',
          video: 'videos/scale_wan22_5b_dog_rl30.mp4',
          poster: 'assets/posters/scale_wan22_5b_dog_rl30.jpg',
          frames6: [
            'assets/strips/scale_wan22_5b_dog_rl30_0.jpg',
            'assets/strips/scale_wan22_5b_dog_rl30_1.jpg',
            'assets/strips/scale_wan22_5b_dog_rl30_2.jpg',
            'assets/strips/scale_wan22_5b_dog_rl30_3.jpg',
            'assets/strips/scale_wan22_5b_dog_rl30_4.jpg',
            'assets/strips/scale_wan22_5b_dog_rl30_5.jpg'
          ],
          highlightCols: [],
          duration: 5.04,
          metrics: 'Reobs. State 0.63, Reobs. Spatial 0.64',
          note: 'Backyard dog: 5B reappears walking toward water bowl.'
        },
        {
          id: 'scale_w22_a14b',
          model: 'Wan-Fun 2.2-A14B',
          paradigm: 'inferred',
          subtitle: '30° R→L yaw',
          role: 'Similar endpoint (A14B)',
          status: 'ok',
          video: 'videos/scale_wan22_a14b_dog_rl30.mp4',
          poster: 'assets/posters/scale_wan22_a14b_dog_rl30.jpg',
          frames6: [
            'assets/strips/scale_wan22_a14b_dog_rl30_0.jpg',
            'assets/strips/scale_wan22_a14b_dog_rl30_1.jpg',
            'assets/strips/scale_wan22_a14b_dog_rl30_2.jpg',
            'assets/strips/scale_wan22_a14b_dog_rl30_3.jpg',
            'assets/strips/scale_wan22_a14b_dog_rl30_4.jpg',
            'assets/strips/scale_wan22_a14b_dog_rl30_5.jpg'
          ],
          highlightCols: [],
          duration: 5.06,
          metrics: 'Reobs. State 0.55, Reobs. Spatial 0.66',
          note: 'Backyard dog: A14B reappears with a similar endpoint.'
        }
      ]
    }
  ],

  teaserSchematic: {
    input: {
      prompt: 'In the bedroom, a cat jumps onto the bed.',
      highlights: ['bedroom', 'cat'],
      expectedLabel: 'Expected World State',
      firstFrame: 'assets/teaser/first_frame.jpg',
      keys: {
        move: ['W', 'A', 'S', 'D'],
        look: ['↑', '←', '↓', '→']
      }
    },
    worldArc: {
      title: 'Interactive World',
      startLabel: 'Start',
      question: 'Is the cat still correct after the camera moves away and returns?',
      frames: [
        { src: 'assets/teaser/arc_0_far_left.jpg', angle: -60, label: '60° left' },
        { src: 'assets/teaser/arc_1_left.jpg', angle: -30, label: '30° left' },
        { src: 'assets/teaser/arc_2_center.jpg', angle: 0, label: 'Start view' },
        { src: 'assets/teaser/arc_3_right.jpg', angle: 30, label: '30° right' },
        { src: 'assets/teaser/arc_4_far_right.jpg', angle: 60, label: '60° right' }
      ]
    },
    expectedVideo: {
      title: 'Expected Video',
      oovLabel: 'Out of View',
      video: 'videos/cat_expected_inspatio_yaw_rl60.mp4',
      poster: 'assets/posters/cat_expected_inspatio_yaw_rl60.jpg',
      frames: [
        { src: 'assets/teaser/exp_0_start.jpg', label: 'Start', oov: false },
        { src: 'assets/teaser/exp_1_turn.jpg', label: 'Turn away', oov: true },
        { src: 'assets/teaser/exp_2_oov.jpg', label: 'Out of view', oov: true },
        { src: 'assets/teaser/exp_3_on_bed.jpg', label: 'On bed', oov: false }
      ]
    },
    stage1Failure: {
      title: 'No robust evolution',
      subtitle: 'When camera moves away',
      callout: 'Dragged by camera, never leaves view',
      video: 'videos/cat_drag_wan22_5b_yaw_rl60.mp4',
      poster: 'assets/posters/cat_drag_wan22_5b_yaw_rl60.jpg',
      frames: [
        'assets/teaser/drag_0.jpg',
        'assets/teaser/drag_1.jpg',
        'assets/teaser/drag_2.jpg'
      ]
    },
    stage2Failure: {
      title: 'No reobserved consistency',
      subtitle: 'When camera returns',
      video: 'videos/cat_reobs_worldplay_yaw_rl60.mp4',
      poster: 'assets/posters/cat_reobs_worldplay_yaw_rl60.jpg',
      modes: [
        {
          id: 'frozen',
          label: 'Frozen or reset',
          src: 'assets/teaser/fail_frozen.jpg',
          video: 'videos/cat_fail_frozen.mp4',
          poster: 'assets/posters/cat_fail_frozen.jpg',
          frames6: [
            'assets/strips/cat_fail_frozen_0.jpg',
            'assets/strips/cat_fail_frozen_1.jpg',
            'assets/strips/cat_fail_frozen_2.jpg',
            'assets/strips/cat_fail_frozen_3.jpg',
            'assets/strips/cat_fail_frozen_4.jpg',
            'assets/strips/cat_fail_frozen_5.jpg'
          ],
          model: 'Spatia',
          paradigm: 'geometry',
          paradigmLabel: 'Geometry-cache (30° R→L)',
          cue: 'Cat leaps early, then resets onto floor on re-observation (Reobs. State 0.54).'
        },
        {
          id: 'vanished',
          label: 'Vanished',
          src: 'assets/teaser/fail_vanished.jpg',
          video: 'videos/cat_fail_vanished.mp4',
          poster: 'assets/posters/cat_fail_vanished.jpg',
          frames6: [
            'assets/strips/cat_fail_vanished_0.jpg',
            'assets/strips/cat_fail_vanished_1.jpg',
            'assets/strips/cat_fail_vanished_2.jpg',
            'assets/strips/cat_fail_vanished_3.jpg',
            'assets/strips/cat_fail_vanished_4.jpg',
            'assets/strips/cat_fail_vanished_5.jpg'
          ],
          model: 'ReCamMaster',
          paradigm: 'source',
          paradigmLabel: 'Source-video (60° L→R)',
          cue: 'Camera pans back to bedroom; cat disappears from both floor and bed.'
        },
        {
          id: 'jump',
          label: 'Position jump',
          src: 'assets/teaser/fail_pos_jump.jpg',
          video: 'videos/cat_fail_jump.mp4',
          poster: 'assets/posters/cat_fail_jump.jpg',
          frames6: [
            'assets/strips/cat_fail_jump_0.jpg',
            'assets/strips/cat_fail_jump_1.jpg',
            'assets/strips/cat_fail_jump_2.jpg',
            'assets/strips/cat_fail_jump_3.jpg',
            'assets/strips/cat_fail_jump_4.jpg',
            'assets/strips/cat_fail_jump_5.jpg'
          ],
          model: 'VerseCrafter',
          paradigm: 'geometry',
          paradigmLabel: 'Geometry-cache (60° R→L)',
          cue: 'Cat teleports abruptly into foreground close-up instead of onto bed.'
        },
        {
          id: 'split',
          label: 'Object split',
          src: 'assets/teaser/fail_split.jpg',
          video: 'videos/cat_fail_split.mp4',
          poster: 'assets/posters/cat_fail_split.jpg',
          frames6: [
            'assets/strips/cat_fail_split_0.jpg',
            'assets/strips/cat_fail_split_1.jpg',
            'assets/strips/cat_fail_split_2.jpg',
            'assets/strips/cat_fail_split_3.jpg',
            'assets/strips/cat_fail_split_4.jpg',
            'assets/strips/cat_fail_split_5.jpg'
          ],
          model: 'LiveWorld',
          paradigm: 'inferred',
          paradigmLabel: 'Model-inferred (60° R→L)',
          cue: 'Target splits into two simultaneous cat instances across left and right floor.'
        }
      ]
    }
  },

  overviewSchematic: {
    input: {
      title: 'Input',
      cameraKeys: {
        move: ['W', 'A', 'S', 'D'],
        look: ['↑', '←', '↓', '→']
      },
      xAxis: 'Spatial',
      yAxis: 'State',
      eventMatrix: [
        { id: 'state', label: 'State', verb: 'lie down', spatial: false, state: true, accent: true },
        { id: 'full', label: 'Full', verb: 'jump up', spatial: true, state: true, accent: true },
        { id: 'none', label: 'None', verb: 'stand, wait', spatial: false, state: false, accent: false },
        { id: 'spatial', label: 'Spatial', verb: 'approach', spatial: true, state: false, accent: false }
      ],
      sceneFrame: 'assets/overview/scene_cat.jpg'
    },
    unifiedControl: {
      title: 'Unified Camera Control',
      interfaces: [
        { id: 'explicit', label: 'Explicit Camera Parameters', accent: false },
        { id: 'actions', label: 'Native Action Signals', accent: false },
        { id: 'geometry', label: 'Rendered Geometric Conditions', accent: false },
        { id: 'prompt', label: 'Camera Prompt for API Models', accent: true }
      ],
      sidecar: 'Unified OpenCV C2W Sidecar'
    },
    trajectoryFan: {
      startLabel: 'Start',
      frames: [
        { src: 'assets/overview/fan_0_start.jpg', angle: 0 },
        { src: 'assets/overview/fan_1_mid.jpg', angle: 30 },
        { src: 'assets/overview/fan_2_away.jpg', angle: 60 }
      ]
    },
    metrics: {
      title: 'WRBench Metric',
      evaluators: [
        { id: 'qwen35', model: 'Qwen 3.5', lines: ['Visible Spatial/State Consistency', 'Reobserved Spatial/State Consistency'], accent: 'c5' },
        { id: 'qwen3vl', model: 'Qwen 3 VL', lines: ['Re-observation Support'], note: '2,073 / 9,600', accent: 'c4' },
        { id: 'dinov2', model: 'DINO v2', lines: ['Visual Integrity'], accent: 'c2' },
        { id: 'vggt', model: 'VGGT-Ω', lines: ['Camera Precision / Alignment'], accent: 'c1' }
      ]
    }
  },

  quickstart: {
    steps: [
      {
        step: 1,
        title: 'Inspect suite',
        cmd: 'wrbench models && wrbench presets',
        desc: 'List models, scenes, and camera presets.'
      },
      {
        step: 2,
        title: 'Compile control',
        cmd: 'wrbench generate --model ... --camera preset:yaw_RL',
        desc: 'Translate one camera request without a GPU.'
      },
      {
        step: 3,
        title: 'Generate videos',
        cmd: '--runtime-config wrbench.runtime.json --no-dry-run',
        desc: 'Run built-in backends or external command templates.'
      },
      {
        step: 4,
        title: 'Validate manifest',
        cmd: 'wrbench eval validate --manifest videos.json',
        desc: 'Verify manifest schema and evaluator readiness.'
      },
      {
        step: 5,
        title: 'Score six dimensions',
        cmd: 'wrbench eval run --manifest videos.json --out-dir eval_out',
        desc: 'Score all six dimensions.'
      }
    ],
    cli: `# Install WRBench (Python >= 3.10)
git clone https://github.com/JinPLu/WRBench.git
cd WRBench
pip install -e .

# 1. Inspect available models, camera presets, and the metric contract
wrbench models
wrbench presets
wrbench eval contract

# 2. Compile a go-and-return camera request on a bundled Natural-25 first frame
IMAGE="$(python -c 'from wrbench.datasets import natural25_first_frame_path; print(natural25_first_frame_path("bedroom_cat_bed_jump"))')"
wrbench generate \\
  --model wan22-fun-5b-cam \\
  --camera preset:yaw_RL \\
  --image "$IMAGE" \\
  --prompt "The cat jumps up onto the bed." \\
  --out out.mp4

# 3. Validate and score generated videos with the six-dimension open-weight evaluators
wrbench doctor --eval --runtime-config wrbench.runtime.json
wrbench eval validate --manifest videos.json
wrbench eval --runtime-config wrbench.runtime.json run \\
  --manifest videos.json \\
  --out-dir eval_out \\
  --target-mode requested_profile`
  }
};
