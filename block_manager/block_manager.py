from collections import deque
import xxhash
import numpy as np


class Sequence:
    # 占位类，仅用于类型注解。真正的 Sequence 通常包含：
    #   - token_ids:           完整的 token id 列表（prompt + 已生成）
    #   - num_blocks:          该序列总共需要多少个物理块（向上取整）
    #   - block_table:         List[int]，记录该序列每个逻辑块对应的物理 block_id
    #   - num_cached_tokens:   命中 prefix cache 的 token 数（这些 token 的 KV 不必重算）
    #   - num_scheduled_tokens:本次调度要计算的新 token 数（prefill 时为 prompt 长度，decode 时为 1）
    #   - block(i):            返回第 i 个逻辑块对应的 token_ids 切片
    #   - __len__():           返回当前序列的 token 总数
    pass


class Block:
    """
    KV Cache 中的单个物理块（block）。

    背景：
        在 PagedAttention / vLLM 风格的推理引擎里，KV cache 不是按序列连续存储的，
        而是被切成固定大小（block_size，例如 16 或 32 个 token）的物理块，
        统一放在一个大的 KV cache pool 中。每个序列通过一张 block_table（逻辑块号 -> 物理块号）
        来索引自己的 KV，从而消除显存碎片、支持动态扩容、并允许多个序列共享同一物理块。

    本类的职责：
        描述一个物理块的「元信息」（不存放真正的 KV 张量，只存 id / 引用计数 / 哈希 / token 列表）。
        通过引用计数（ref_count）支持多个序列共享同一块（这是 prefix caching 的关键）。
    """

    def __init__(self, block_id):
        # 物理块编号，与 KV cache pool 中的 slot 一一对应；
        # 整个 BlockManager 生命周期内不会变化。
        self.block_id = block_id

        # 引用计数：当前有多少个 Sequence 的 block_table 引用了这个块。
        #   = 0  -> 该块空闲，可被回收
        #   >= 1 -> 该块在用；为 N 表示有 N 个序列共享这块（prefix cache 命中时会出现）
        self.ref_count = 0

        # 该块「写满后」的内容哈希，作为 prefix cache 的索引键。
        #   -1  -> 尚未计算（块未写满，或者刚被 reset 还未填充完成）
        #   其他 -> 由 compute_hash(prev_block_hash, token_ids) 得到的 64bit 整数
        self.hash = -1

        # 该块实际存储的 token id 列表。
        # 主要用于哈希命中后做精确比对，防御极小概率的 64bit 哈希碰撞。
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        """块写满后调用：登记该块的哈希和 token 序列，使其可被后续请求复用。

        只有写满（恰好 block_size 个 token）的块才会被登记到 prefix cache，
        部分填充的块语义不固定，无法安全复用。
        """
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """重新分配该块时调用：清空 prefix cache 元信息，并把引用计数置为 1。

        ref_count 直接置 1（而不是 +=1），是因为「分配」语义意味着这是这个块的全新生命周期，
        分配方就是它的第一个使用者。
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """
    KV Cache 物理块管理器。

    核心职责：
        1. 池化管理 num_blocks 个物理块的「分配 / 释放」（free_block_ids 与 used_block_ids）。
        2. 通过链式哈希实现 prefix caching：
           当多个请求共享相同 prompt 前缀时，可直接复用之前已经计算好的 KV 块，
           跳过重复的 prefill 计算，显著降低首 token 延迟和显存占用。
        3. 在 decode 过程中按需为序列追加新的物理块。

    Prefix caching 的工作机理：
        - 每个写满的块计算一个 hash = xxh64(prev_block_hash || token_ids)；
        - 由于哈希链式依赖前一块，只要前缀的 token 序列完全一致，对应位置块的 hash 就一定一致；
        - hash_to_block_id 维护「hash -> block_id」的反向索引，新请求查表即可发现可复用的块；
        - 命中后通过引用计数共享该块，无需新申请显存，也无需重算 KV。
    """

    def __init__(self, num_blocks: int, block_size: int):
        # 每个块容纳的 token 数（一般等于 PagedAttention 配置中的 block size）。
        self.block_size = block_size

        # 所有物理块的元信息数组；下标即 block_id。
        # 真正的 KV 张量放在外部 KV cache pool 中，这里只管理元数据。
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]

        # prefix cache 反向索引：块内容哈希 -> 对应的 block_id。
        # 注意一个 block_id 同一时刻最多对应一个 hash，但 hash 可能会被新分配「覆盖」掉旧 block 的注册。
        self.hash_to_block_id: dict[int, int] = dict()

        # 空闲块队列。使用 deque 是为了 O(1) 的两端操作，
        # 并且天然形成 FIFO：最久没被使用的块最先被取出，从而带有 LRU 风味
        # （已释放但尚未被覆盖的块仍可能被命中复用，实现 "soft" prefix cache）。
        self.free_block_ids: deque[int] = deque(range(num_blocks))

        # 当前在用块的集合，便于 O(1) 判断某块是否在用、是否需要从 free 队列中移除。
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        计算一个块的内容哈希：hash = xxh64(prefix_hash || token_ids)。

        参数:
            token_ids: 当前块的 token id 列表（长度通常等于 block_size）。
            prefix:    前一个块的 hash；首块传 -1 表示无前缀。

        设计说明：
            把前一块的 hash 作为前缀混入，实现「链式哈希」——
            只要任意一处前缀的 token 不同，后续所有块的 hash 都会发生变化，
            因此哈希命中即可强保证「从开头到当前块」的 token 完全一致（再加 token_ids 精确比对兜底）。

        返回:
            64 bit 无符号整数哈希值。
        """
        h = xxhash.xxh64()
        if prefix != -1:
            # 用 little-endian 8 字节序列化前缀 hash，确保跨平台一致。
            h.update(prefix.to_bytes(8, "little"))
        # token_ids 转成 numpy 数组后再取 bytes，比逐个 int 更新更快，
        # 且避免 Python int 的不定长序列化带来的歧义。
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        """
        从空闲队列头部取出一个块用于「全新写入」，并清掉它残留的 prefix cache 注册。

        取自 deque 的左端 -> 配合 _deallocate_block 在右端入队，形成 FIFO/LRU 行为：
        最近被释放的块会留在队尾，老旧的块先被回收覆盖。
        """
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        # 不变量：进入空闲队列的块 ref_count 必须已经为 0。
        assert block.ref_count == 0

        # 该块在被释放后并未立刻清空 hash 信息（见 _deallocate_block 的注释），
        # 所以它可能仍以「旧内容」的身份挂在 hash_to_block_id 中。
        # 现在它即将被覆写为新内容，必须先从 prefix cache 索引中摘除，避免后续误命中。
        # 加 `== block_id` 的判断：极端情况下同一个 hash 可能已被新块抢注，这里只删自己注册的那条。
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]

        block.reset()                  # ref_count = 1, hash = -1, token_ids = []
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        """
        将引用计数已归零的块归还到空闲队列。

        关键设计：**不清空** block.hash / block.token_ids。
        这样块虽然「逻辑空闲」，但仍以旧内容的身份保留在 hash_to_block_id 中，
        后续新请求若有相同前缀，依旧可以命中复用 —— 这正是 prefix cache 在序列结束后仍然有效的关键。
        真正的清理被推迟到该块被 _allocate_block 取走、即将被覆写的那一刻。
        """
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        # 入队尾：越晚释放的块越晚被回收（FIFO -> 近似 LRU）。
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        """判断该序列是否能被分配，并预先计算 prefix cache 命中的块数。

        返回值：
            -1                  -> 空闲块不足，当前调度无法容纳该序列；
            >=0 num_cached_blocks -> 可分配；前缀缓存命中的块数（用于 allocate 阶段复用）。

        算法：
            从首块开始逐块 compute_hash 并查 hash_to_block_id：
              - 命中且 token_ids 完全一致 -> 视为可复用，命中数 +1；
              - 任一块未命中 -> 立即停止（prefix cache 必须是「连续」前缀，不允许跳块）。
            最后用「实际仍需要新分配的块数」与空闲队列长度比较，决定能否容纳。
        """
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks  # 初始假设所有块都需要新分配，命中后再减

        # 只遍历到 num_blocks - 1：最后一个逻辑块通常未写满（尾部不足 block_size），
        # 未写满的块没有稳定哈希，也没有登记到 prefix cache，因此不参与命中判定。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)

            # 哈希命中后再做 token 精确比对：防御 64bit xxh64 极小概率的碰撞，
            # 也防御 hash_to_block_id 索引被新块覆写、但旧块对应 token 已不一致的情况。
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break

            num_cached_blocks += 1

            # 命中的块状态分两种：
            #   - 已在 used_block_ids 中（其它序列也在用）：直接 ref_count += 1 共享，不消耗空闲块；
            #   - 仍在 free_block_ids 中（已释放但保留了 cache 内容）：
            #       仍需把它从空闲队列中拿出来转为在用，因此「空闲块需求」并没有真正减少 -> num_new_blocks 不减。
            if block_id in self.used_block_ids:
                num_new_blocks -= 1

        # 若剩余空闲块不足以满足「未命中 + 命中但仍在 free 中」的总需求，则本次调度失败。
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        """为序列正式分配物理块，前 num_cached_blocks 个直接复用 prefix cache。

        前置条件：seq.block_table 必须为空（即从未分配过）。
        通常 num_cached_blocks 直接由 can_allocate() 返回值传入，保持两次调用的一致性。
        """
        assert not seq.block_table
        h = -1

        # ---- 1) 前缀缓存命中部分：复用已有块 ----
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            # 这里直接用 [] 索引而不是 .get：can_allocate 已经保证此处必然命中，
            # 若为 KeyError 说明上下游状态不一致，应当尽早暴露。
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]

            if block_id in self.used_block_ids:
                # 该块仍在被其它序列使用 —— 直接共享，引用计数 +1，无需触碰 free 队列。
                block.ref_count += 1
            else:
                # 该块虽空闲但 cache 内容仍然有效 —— 把它从 free 队列拉回 used 集合。
                # 注意 deque.remove 是 O(N)；在缓存命中率高、free 队列长度可控的场景下可以接受。
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)

            seq.block_table.append(block_id)

        # ---- 2) 未命中部分：从空闲队列正常分配新块 ----
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())

        # 记录该序列已经命中 cache 的 token 数。
        # prefill 阶段会跳过这些 token 的重新计算（因为它们的 KV 已经在复用的物理块里了）。
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        """释放序列占用的全部物理块（一般在序列结束 / 被抢占时调用）。

        逆序遍历的原因：
            block_table 越靠后的块通常是越新写入的（decode 后期生成的）。
            逆序遍历 + append 到 free 队列尾部，使得「越晚生成的块越晚被复用覆盖」，
            从而和 _allocate_block 从队首取的 FIFO/LRU 策略协同 ——
            优先覆盖最旧的块，最大化保留新近内容做 prefix cache 命中。
        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            # 只有当所有引用都释放后才真正回收；共享块在其它序列还在用时不会被归还。
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """decode 阶段：判断能否为该序列再「写入」一个新生成的 token。

        触发新分配块的条件：
            len(seq) % block_size == 1
        含义：当前 token 是「新一块的第 1 个 token」（前一块刚好填满），需要为它申请一个空块。
        其余情况（len % block_size != 1）说明仍可写入当前最后一块，无需空闲块。

        Python 中 bool 可作为 0/1 整数参与比较：右侧是 0 或 1，
        因此该表达式等价于：
            「需要新块时，要求 free_block_ids 至少有 1 个；不需要时永远 True。」
        """
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """decode 阶段在生成完一个新 token 之后，按需为该序列追加一个物理块。

        与 can_append 配套使用：can_append 检查可行性，may_append 真正执行分配。
        仅在「新 token 是新块的第 1 个 token」时分配新块；否则什么都不做（直接写入当前末块）。
        """
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        """对本次调度后「新写满」的块计算并登记哈希，使其能被后续请求 prefix-cache 命中。

        范围计算：
            start = num_cached_tokens // block_size
                    -> 从第一个「非缓存」块开始（前面那些是命中复用的，hash 早已存在）
            end   = (num_cached_tokens + num_scheduled_tokens) // block_size
                    -> 到「本次调度后已写满的最后一块」的下一位（半开区间 [start, end)）

        只对「整块写满」的部分登记 —— 未写满的尾块语义不固定，不能进入 prefix cache。

        链式哈希：
            首块的 prefix 取前一块（block_table[start - 1]）已经存好的 hash；
            若 start == 0（整条序列都是新写入），则用 -1 表示无前缀。
        """
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            # 本次没有新写满任何块（例如 decode 只写了 block 中部一个 token），无需登记。
            return

        # 以前一块（如果有）的 hash 作为本次链式哈希的起点。
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1

        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            # 登记到反向索引；如果同一个 hash 之前已绑定到别的 block，则被覆盖，
            # 旧 block 的 hash 字段虽然还在，但 _allocate_block 会在覆写时清理这层悬挂引用。
            self.hash_to_block_id[h] = block.block_id
