# 模块 1: C/C++ 编程基础与算法

**重要性**: ⭐⭐⭐⭐⭐ (极高，基础必考)  
**预计面试题数**: 50+  
**学习时间**: 2-3 天  
**难度**: 中高

---

## 📋 知识点概览

### 1. 数据结构（必考）
- 线性结构：数组、链表、栈、队列
- 树结构：二叉树、BST、AVL、红黑树、B 树
- 图结构：邻接表、邻接矩阵、拓扑排序
- 哈希表：碰撞处理、负载因子
- 堆：大顶堆、小顶堆

### 2. 算法（必考）
- 排序：快排、归并、堆排
- 搜索：二分查找、DFS、BFS
- 动态规划：背包、最长子序列
- 贪心算法
- 分治算法

### 3. C++ 特性（高频）
- RAII 资源管理
- 智能指针：unique_ptr、shared_ptr
- 移动语义：std::move、右值引用
- 模板编程
- STL 容器与算法

### 4. 内存管理（高频）
- new/delete vs malloc/free
- 内存泄漏检测
- 内存对齐
- 智能指针原理

### 5. 多线程编程（高频）
- mutex、lock_guard
- condition_variable
- 线程池实现
- 死锁预防

---

## 📝 面试题目清单

### 一、数据结构基础（15 题）

#### 1. 实现一个栈，支持 O(1) 时间内获取最小值
**考察点**: 栈的应用、辅助栈

<details>
<summary>解题思路</summary>

使用两个栈：
- 主栈：存储所有元素
- 辅助栈：存储当前最小值

```cpp
class MinStack {
private:
    std::stack<int> dataStack;
    std::stack<int> minStack;
    
public:
    void push(int val) {
        dataStack.push(val);
        if (minStack.empty() || val <= minStack.top()) {
            minStack.push(val);
        }
    }
    
    void pop() {
        if (dataStack.top() == minStack.top()) {
            minStack.pop();
        }
        dataStack.pop();
    }
    
    int top() {
        return dataStack.top();
    }
    
    int getMin() {
        return minStack.top();
    }
};
```

**时间复杂度**: O(1)  
**空间复杂度**: O(n)
</details>

---

#### 2. 用两个栈实现队列
**考察点**: 栈和队列的转换

<details>
<summary>解题思路</summary>

```cpp
class MyQueue {
private:
    std::stack<int> inStack;   // 入队栈
    std::stack<int> outStack;  // 出队栈
    
public:
    void push(int x) {
        inStack.push(x);
    }
    
    int pop() {
        if (outStack.empty()) {
            while (!inStack.empty()) {
                outStack.push(inStack.top());
                inStack.pop();
            }
        }
        int val = outStack.top();
        outStack.pop();
        return val;
    }
    
    int peek() {
        if (outStack.empty()) {
            while (!inStack.empty()) {
                outStack.push(inStack.top());
                inStack.pop();
            }
        }
        return outStack.top();
    }
    
    bool empty() {
        return inStack.empty() && outStack.empty();
    }
};
```

**关键**: 出队时才从 inStack 倒入 outStack
</details>

---

#### 3. LRU 缓存实现
**考察点**: 哈希表 + 双向链表

<details>
<summary>解题思路</summary>

```cpp
class LRUCache {
private:
    struct Node {
        int key, value;
        Node* prev;
        Node* next;
        Node(int k, int v) : key(k), value(v), prev(nullptr), next(nullptr) {}
    };
    
    int capacity;
    unordered_map<int, Node*> cache;
    Node* head;  // 哨兵节点
    Node* tail;  // 哨兵节点
    
    void moveToHead(Node* node) {
        removeNode(node);
        addToHead(node);
    }
    
    void removeNode(Node* node) {
        node->prev->next = node->next;
        node->next->prev = node->prev;
    }
    
    void addToHead(Node* node) {
        node->next = head->next;
        node->prev = head;
        head->next->prev = node;
        head->next = node;
    }
    
    Node* removeTail() {
        Node* node = tail->prev;
        removeNode(node);
        return node;
    }
    
public:
    LRUCache(int capacity) : capacity(capacity) {
        head = new Node(0, 0);
        tail = new Node(0, 0);
        head->next = tail;
        tail->prev = head;
    }
    
    int get(int key) {
        if (cache.find(key) == cache.end()) return -1;
        Node* node = cache[key];
        moveToHead(node);
        return node->value;
    }
    
    void put(int key, int value) {
        if (cache.find(key) != cache.end()) {
            Node* node = cache[key];
            node->value = value;
            moveToHead(node);
        } else {
            Node* node = new Node(key, value);
            cache[key] = node;
            addToHead(node);
            
            if (cache.size() > capacity) {
                Node* removed = removeTail();
                cache.erase(removed->key);
                delete removed;
            }
        }
    }
};
```

**时间复杂度**: O(1)  
**空间复杂度**: O(capacity)
</details>

---

#### 4. 反转链表（递归和迭代两种方法）
**考察点**: 链表操作

<details>
<summary>解题思路</summary>

**迭代法**:
```cpp
ListNode* reverseList(ListNode* head) {
    ListNode* prev = nullptr;
    ListNode* curr = head;
    
    while (curr) {
        ListNode* next = curr->next;
        curr->next = prev;
        prev = curr;
        curr = next;
    }
    
    return prev;
}
```

**递归法**:
```cpp
ListNode* reverseList(ListNode* head) {
    if (!head || !head->next) return head;
    
    ListNode* newHead = reverseList(head->next);
    head->next->next = head;
    head->next = nullptr;
    
    return newHead;
}
```

**时间复杂度**: O(n)  
**空间复杂度**: 迭代 O(1), 递归 O(n)
</details>

---

#### 5. 二叉树的三种遍历（前序、中序、后序）
**考察点**: 树的遍历

<details>
<summary>解题思路</summary>

**前序遍历（递归）**:
```cpp
void preorder(TreeNode* root, vector<int>& result) {
    if (!root) return;
    result.push_back(root->val);
    preorder(root->left, result);
    preorder(root->right, result);
}
```

**中序遍历（迭代）**:
```cpp
vector<int> inorderTraversal(TreeNode* root) {
    vector<int> result;
    stack<TreeNode*> stk;
    TreeNode* curr = root;
    
    while (curr || !stk.empty()) {
        while (curr) {
            stk.push(curr);
            curr = curr->left;
        }
        curr = stk.top();
        stk.pop();
        result.push_back(curr->val);
        curr = curr->right;
    }
    
    return result;
}
```

**后序遍历（迭代）**:
```cpp
vector<int> postorderTraversal(TreeNode* root) {
    vector<int> result;
    if (!root) return result;
    
    stack<TreeNode*> stk;
    TreeNode* prev = nullptr;
    
    while (root || !stk.empty()) {
        while (root) {
            stk.push(root);
            root = root->left;
        }
        root = stk.top();
        if (!root->right || root->right == prev) {
            result.push_back(root->val);
            stk.pop();
            prev = root;
            root = nullptr;
        } else {
            root = root->right;
        }
    }
    
    return result;
}
```
</details>

---

#### 6-15. 更多数据结构题目

6. **判断链表是否有环**（快慢指针）
7. **找到链表环的入口**（Floyd 算法）
8. **合并两个有序链表**
9. **二叉树的层序遍历**（BFS）
10. **二叉树的最大深度**
11. **二叉搜索树的验证**
12. **二叉树的最近公共祖先**
13. **实现前缀树（Trie）**
14. **实现哈希表（处理碰撞）**
15. **实现优先队列（堆）**

---

### 二、算法进阶（20 题）

#### 16. 快速排序实现及优化
**考察点**: 排序算法、分治思想

<details>
<summary>解题思路</summary>

**标准快排**:
```cpp
void quickSort(vector<int>& nums, int left, int right) {
    if (left >= right) return;
    
    int pivot = partition(nums, left, right);
    quickSort(nums, left, pivot - 1);
    quickSort(nums, pivot + 1, right);
}

int partition(vector<int>& nums, int left, int right) {
    int pivot = nums[right];
    int i = left - 1;
    
    for (int j = left; j < right; j++) {
        if (nums[j] < pivot) {
            i++;
            swap(nums[i], nums[j]);
        }
    }
    
    swap(nums[i + 1], nums[right]);
    return i + 1;
}
```

**优化策略**:
1. **三数取中法**: 选择 left、mid、right 的中位数作为 pivot
2. **小数组插入排序**: 当子数组大小 < 10 时用插入排序
3. **三路快排**: 处理大量重复元素

```cpp
// 三数取中
int medianOfThree(vector<int>& nums, int left, int right) {
    int mid = left + (right - left) / 2;
    if (nums[left] > nums[mid]) swap(nums[left], nums[mid]);
    if (nums[mid] > nums[right]) swap(nums[mid], nums[right]);
    if (nums[left] > nums[mid]) swap(nums[left], nums[mid]);
    return mid;
}
```

**时间复杂度**: 平均 O(n log n), 最坏 O(n²)  
**空间复杂度**: O(log n)
</details>

---

#### 17. 归并排序及应用
**考察点**: 分治、稳定排序

<details>
<summary>解题思路</summary>

```cpp
void mergeSort(vector<int>& nums, int left, int right) {
    if (left >= right) return;
    
    int mid = left + (right - left) / 2;
    mergeSort(nums, left, mid);
    mergeSort(nums, mid + 1, right);
    merge(nums, left, mid, right);
}

void merge(vector<int>& nums, int left, int mid, int right) {
    vector<int> temp(right - left + 1);
    int i = left, j = mid + 1, k = 0;
    
    while (i <= mid && j <= right) {
        if (nums[i] <= nums[j]) {
            temp[k++] = nums[i++];
        } else {
            temp[k++] = nums[j++];
        }
    }
    
    while (i <= mid) temp[k++] = nums[i++];
    while (j <= right) temp[k++] = nums[j++];
    
    for (int i = 0; i < temp.size(); i++) {
        nums[left + i] = temp[i];
    }
}
```

**应用**: 求逆序对数量

**时间复杂度**: O(n log n)  
**空间复杂度**: O(n)
</details>

---

#### 18. 二分查找及变种
**考察点**: 二分思想

<details>
<summary>解题思路</summary>

**标准二分**:
```cpp
int binarySearch(vector<int>& nums, int target) {
    int left = 0, right = nums.size() - 1;
    
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) return mid;
        else if (nums[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    
    return -1;
}
```

**变种 1: 找第一个等于 target 的位置**:
```cpp
int findFirst(vector<int>& nums, int target) {
    int left = 0, right = nums.size() - 1;
    int result = -1;
    
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) {
            result = mid;
            right = mid - 1;  // 继续向左找
        } else if (nums[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    return result;
}
```

**变种 2: 旋转数组搜索**:
```cpp
int searchRotated(vector<int>& nums, int target) {
    int left = 0, right = nums.size() - 1;
    
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) return mid;
        
        if (nums[left] <= nums[mid]) {  // 左半部分有序
            if (nums[left] <= target && target < nums[mid]) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        } else {  // 右半部分有序
            if (nums[mid] < target && target <= nums[right]) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
    }
    
    return -1;
}
```
</details>

---

#### 19. 动态规划经典问题
**考察点**: DP 思想

<details>
<summary>解题思路</summary>

**问题 1: 最长递增子序列（LIS）**
```cpp
int lengthOfLIS(vector<int>& nums) {
    int n = nums.size();
    vector<int> dp(n, 1);
    int maxLen = 1;
    
    for (int i = 1; i < n; i++) {
        for (int j = 0; j < i; j++) {
            if (nums[j] < nums[i]) {
                dp[i] = max(dp[i], dp[j] + 1);
            }
        }
        maxLen = max(maxLen, dp[i]);
    }
    
    return maxLen;
}

// 优化版本（二分+贪心）: O(n log n)
int lengthOfLIS_Optimized(vector<int>& nums) {
    vector<int> tails;
    
    for (int num : nums) {
        auto it = lower_bound(tails.begin(), tails.end(), num);
        if (it == tails.end()) {
            tails.push_back(num);
        } else {
            *it = num;
        }
    }
    
    return tails.size();
}
```

**问题 2: 0-1 背包**
```cpp
int knapsack(vector<int>& weights, vector<int>& values, int capacity) {
    int n = weights.size();
    vector<vector<int>> dp(n + 1, vector<int>(capacity + 1, 0));
    
    for (int i = 1; i <= n; i++) {
        for (int w = 0; w <= capacity; w++) {
            if (weights[i-1] <= w) {
                dp[i][w] = max(dp[i-1][w], 
                              dp[i-1][w - weights[i-1]] + values[i-1]);
            } else {
                dp[i][w] = dp[i-1][w];
            }
        }
    }
    
    return dp[n][capacity];
}

// 空间优化版本
int knapsack_Optimized(vector<int>& weights, vector<int>& values, int capacity) {
    vector<int> dp(capacity + 1, 0);
    
    for (int i = 0; i < weights.size(); i++) {
        for (int w = capacity; w >= weights[i]; w--) {
            dp[w] = max(dp[w], dp[w - weights[i]] + values[i]);
        }
    }
    
    return dp[capacity];
}
```

**问题 3: 最长公共子序列（LCS）**
```cpp
int longestCommonSubsequence(string text1, string text2) {
    int m = text1.size(), n = text2.size();
    vector<vector<int>> dp(m + 1, vector<int>(n + 1, 0));
    
    for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
            if (text1[i-1] == text2[j-1]) {
                dp[i][j] = dp[i-1][j-1] + 1;
            } else {
                dp[i][j] = max(dp[i-1][j], dp[i][j-1]);
            }
        }
    }
    
    return dp[m][n];
}
```
</details>

---

#### 20-35. 更多算法题目

20. **DFS 深度优先搜索**（岛屿数量）
21. **BFS 广度优先搜索**（最短路径）
22. **拓扑排序**（课程表问题）
23. **Dijkstra 最短路径**
24. **Floyd-Warshall 算法**
25. **并查集实现**
26. **滑动窗口最大值**
27. **接雨水问题**
28. **股票买卖最佳时机**
29. **回溯算法**（N 皇后）
30. **贪心算法**（区间调度）
31. **字符串匹配**（KMP 算法）
32. **最小生成树**（Kruskal/Prim）
33. **位运算技巧**
34. **单调栈应用**
35. **前缀和与差分数组**

---

### 三、C++ 特性（10 题）

#### 36. 智能指针的实现原理
**考察点**: RAII、引用计数

<details>
<summary>解题思路</summary>

**unique_ptr 简化实现**:
```cpp
template<typename T>
class UniquePtr {
private:
    T* ptr;
    
public:
    explicit UniquePtr(T* p = nullptr) : ptr(p) {}
    
    ~UniquePtr() {
        delete ptr;
    }
    
    // 禁止拷贝
    UniquePtr(const UniquePtr&) = delete;
    UniquePtr& operator=(const UniquePtr&) = delete;
    
    // 支持移动
    UniquePtr(UniquePtr&& other) noexcept : ptr(other.ptr) {
        other.ptr = nullptr;
    }
    
    UniquePtr& operator=(UniquePtr&& other) noexcept {
        if (this != &other) {
            delete ptr;
            ptr = other.ptr;
            other.ptr = nullptr;
        }
        return *this;
    }
    
    T& operator*() const { return *ptr; }
    T* operator->() const { return ptr; }
    T* get() const { return ptr; }
    
    T* release() {
        T* temp = ptr;
        ptr = nullptr;
        return temp;
    }
    
    void reset(T* p = nullptr) {
        delete ptr;
        ptr = p;
    }
};
```

**shared_ptr 简化实现**:
```cpp
template<typename T>
class SharedPtr {
private:
    T* ptr;
    int* refCount;
    
public:
    explicit SharedPtr(T* p = nullptr) 
        : ptr(p), refCount(p ? new int(1) : nullptr) {}
    
    ~SharedPtr() {
        release();
    }
    
    SharedPtr(const SharedPtr& other) 
        : ptr(other.ptr), refCount(other.refCount) {
        if (refCount) (*refCount)++;
    }
    
    SharedPtr& operator=(const SharedPtr& other) {
        if (this != &other) {
            release();
            ptr = other.ptr;
            refCount = other.refCount;
            if (refCount) (*refCount)++;
        }
        return *this;
    }
    
    T& operator*() const { return *ptr; }
    T* operator->() const { return ptr; }
    T* get() const { return ptr; }
    int use_count() const { return refCount ? *refCount : 0; }
    
private:
    void release() {
        if (refCount && --(*refCount) == 0) {
            delete ptr;
            delete refCount;
        }
    }
};
```

**关键点**:
- unique_ptr: 独占所有权，禁止拷贝，支持移动
- shared_ptr: 共享所有权，引用计数，自动释放
- weak_ptr: 解决循环引用问题
</details>

---

#### 37. 移动语义和右值引用
**考察点**: C++11 特性

<details>
<summary>解题思路</summary>

**右值引用基础**:
```cpp
void process(int& lvalue) {
    std::cout << "Lvalue reference: " << lvalue << std::endl;
}

void process(int&& rvalue) {
    std::cout << "Rvalue reference: " << rvalue << std::endl;
}

int main() {
    int x = 10;
    process(x);           // 调用 lvalue 版本
    process(20);          // 调用 rvalue 版本
    process(std::move(x)); // 强制调用 rvalue 版本
}
```

**移动构造函数和移动赋值**:
```cpp
class String {
private:
    char* data;
    size_t size;
    
public:
    // 构造函数
    String(const char* str = "") {
        size = strlen(str);
        data = new char[size + 1];
        strcpy(data, str);
    }
    
    // 拷贝构造（深拷贝）
    String(const String& other) {
        size = other.size;
        data = new char[size + 1];
        strcpy(data, other.data);
    }
    
    // 移动构造（浅拷贝 + 转移所有权）
    String(String&& other) noexcept 
        : data(other.data), size(other.size) {
        other.data = nullptr;
        other.size = 0;
    }
    
    // 拷贝赋值
    String& operator=(const String& other) {
        if (this != &other) {
            delete[] data;
            size = other.size;
            data = new char[size + 1];
            strcpy(data, other.data);
        }
        return *this;
    }
    
    // 移动赋值
    String& operator=(String&& other) noexcept {
        if (this != &other) {
            delete[] data;
            data = other.data;
            size = other.size;
            other.data = nullptr;
            other.size = 0;
        }
        return *this;
    }
    
    ~String() {
        delete[] data;
    }
};
```

**性能对比**:
```cpp
String s1("Hello");
String s2 = s1;              // 拷贝构造，深拷贝
String s3 = std::move(s1);   // 移动构造，浅拷贝（高效）
```

**关键点**:
- 移动语义避免不必要的深拷贝
- std::move 将左值转换为右值
- 移动构造/赋值后，源对象处于有效但未定义状态
</details>

---

#### 38-45. 更多 C++ 特性

38. **虚函数和多态机制**
39. **RAII 资源管理**
40. **模板特化与偏特化**
41. **lambda 表达式**
42. **constexpr 编译期计算**
43. **STL 容器底层实现**（vector/map/unordered_map）
44. **C++11/14/17/20 新特性**
45. **异常处理机制**

---

### 四、内存管理（5 题）

#### 46. new/delete 和 malloc/free 的区别
**考察点**: 内存管理

<details>
<summary>答案要点</summary>

| 特性 | new/delete | malloc/free |
|------|-----------|-------------|
| **类型** | C++ 运算符 | C 库函数 |
| **返回值** | 具体类型指针 | void* 需要转换 |
| **构造/析构** | 自动调用 | 不调用 |
| **大小** | 编译器自动计算 | 需要手动指定 |
| **失败处理** | 抛出 std::bad_alloc | 返回 NULL |
| **重载** | 可以重载 | 不能重载 |
| **数组** | new[] / delete[] | malloc 需计算大小 |

**示例**:
```cpp
// new/delete
MyClass* obj1 = new MyClass();      // 分配 + 构造
delete obj1;                        // 析构 + 释放

MyClass* arr1 = new MyClass[10];    // 分配 + 构造10个对象
delete[] arr1;                      // 析构10个对象 + 释放

// malloc/free
MyClass* obj2 = (MyClass*)malloc(sizeof(MyClass));  // 只分配
// 需要手动调用构造函数（placement new）
new(obj2) MyClass();
obj2->~MyClass();                   // 手动析构
free(obj2);                         // 释放
```

**注意事项**:
- 不要混用（new 配 delete，malloc 配 free）
- 对象类型优先用 new/delete
- POD 类型可以用 malloc/free
</details>

---

#### 47. 内存泄漏的检测和预防
**考察点**: 内存管理实践

<details>
<summary>答案要点</summary>

**常见内存泄漏场景**:
1. 忘记 delete
2. 异常导致 delete 未执行
3. 循环引用（shared_ptr）
4. 容器中存储指针未释放

**检测工具**:
- **Valgrind**: Linux 下最常用
- **AddressSanitizer**: GCC/Clang 编译选项
- **Visual Studio**: 内存泄漏检测器
- **heaptrack**: 堆内存分析

**预防方法**:
```cpp
// 1. 使用智能指针
std::unique_ptr<int> ptr(new int(10));  // 自动释放

// 2. RAII 资源管理
class FileHandle {
    FILE* file;
public:
    FileHandle(const char* name) : file(fopen(name, "r")) {}
    ~FileHandle() { if (file) fclose(file); }
};

// 3. 容器管理指针
std::vector<std::unique_ptr<MyClass>> vec;
vec.push_back(std::make_unique<MyClass>());  // 自动管理

// 4. 避免循环引用
class Node {
    std::shared_ptr<Node> next;
    std::weak_ptr<Node> prev;  // 使用 weak_ptr 打破循环
};
```

**AddressSanitizer 使用**:
```bash
g++ -fsanitize=address -g main.cpp -o main
./main
```
</details>

---

#### 48-50. 更多内存管理

48. **内存对齐原理和应用**
49. **内存池实现**
50. **内存碎片问题**

---

### 五、多线程编程（5 题）

#### 51. 实现线程安全的单例模式
**考察点**: 单例模式、线程安全

<details>
<summary>解题思路</summary>

**方法 1: Meyers' Singleton（C++11 推荐）**
```cpp
class Singleton {
public:
    static Singleton& getInstance() {
        static Singleton instance;  // C++11 保证线程安全
        return instance;
    }
    
    // 禁止拷贝和赋值
    Singleton(const Singleton&) = delete;
    Singleton& operator=(const Singleton&) = delete;
    
private:
    Singleton() {}
    ~Singleton() {}
};
```

**方法 2: 双检锁（Double-Checked Locking）**
```cpp
class Singleton {
private:
    static std::atomic<Singleton*> instance;
    static std::mutex mtx;
    
    Singleton() {}
    
public:
    static Singleton* getInstance() {
        Singleton* tmp = instance.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        
        if (tmp == nullptr) {
            std::lock_guard<std::mutex> lock(mtx);
            tmp = instance.load(std::memory_order_relaxed);
            if (tmp == nullptr) {
                tmp = new Singleton();
                std::atomic_thread_fence(std::memory_order_release);
                instance.store(tmp, std::memory_order_relaxed);
            }
        }
        return tmp;
    }
};
```

**推荐**: Meyers' Singleton，简洁且线程安全
</details>

---

#### 52. 生产者-消费者模型
**考察点**: 条件变量、互斥锁

<details>
<summary>解题思路</summary>

```cpp
#include <queue>
#include <mutex>
#include <condition_variable>

template<typename T>
class BoundedQueue {
private:
    std::queue<T> queue;
    size_t capacity;
    std::mutex mtx;
    std::condition_variable notFull;
    std::condition_variable notEmpty;
    
public:
    BoundedQueue(size_t cap) : capacity(cap) {}
    
    void produce(const T& item) {
        std::unique_lock<std::mutex> lock(mtx);
        notFull.wait(lock, [this]() {
            return queue.size() < capacity;
        });
        
        queue.push(item);
        notEmpty.notify_one();
    }
    
    T consume() {
        std::unique_lock<std::mutex> lock(mtx);
        notEmpty.wait(lock, [this]() {
            return !queue.empty();
        });
        
        T item = queue.front();
        queue.pop();
        notFull.notify_one();
        return item;
    }
};

// 使用示例
void producer(BoundedQueue<int>& q) {
    for (int i = 0; i < 100; i++) {
        q.produce(i);
        std::cout << "Produced: " << i << std::endl;
    }
}

void consumer(BoundedQueue<int>& q) {
    for (int i = 0; i < 100; i++) {
        int item = q.consume();
        std::cout << "Consumed: " << item << std::endl;
    }
}
```

**关键点**:
- unique_lock 支持手动 unlock
- condition_variable 避免忙等待
- wait 需要配合 predicate 避免虚假唤醒
</details>

---

#### 53-55. 更多多线程

53. **线程池实现**
54. **死锁检测和预防**
55. **读写锁实现**

---

## 🎯 LeetCode 刷题推荐

### 必刷题目（按优先级）

#### 高频题（前 20）
1. 两数之和（HashMap）
2. 三数之和（双指针）
3. 反转链表
4. 合并两个有序链表
5. 环形链表
6. 二叉树的中序遍历
7. 二叉树的层序遍历
8. 验证二叉搜索树
9. 二叉树的最大深度
10. 对称二叉树
11. 爬楼梯（DP）
12. 打家劫舍（DP）
13. 最大子数组和
14. 买卖股票的最佳时机
15. 旋转数组
16. 字符串解码
17. 括号生成（回溯）
18. 全排列（回溯）
19. 组合总和（回溯）
20. 岛屿数量（DFS/BFS）

#### 进阶题（21-50）
21. LRU 缓存
22. 最小栈
23. 滑动窗口最大值
24. 接雨水
25. 最长递增子序列
26. 编辑距离
27. 正则表达式匹配
28. 通配符匹配
29. 最长公共子序列
30. 0-1 背包问题

（继续 31-50...）

---

## 💡 答题技巧

### 1. 结构化回答
```
1. 理解问题：复述题意，确认边界条件
2. 思路分析：说出可能的方案及时间复杂度
3. 代码实现：边写边讲解关键步骤
4. 测试验证：举例测试，考虑边界情况
5. 优化讨论：是否有更好的方法
```

### 2. 常用技巧
- **双指针**: 快慢指针、左右指针
- **滑动窗口**: 固定窗口、可变窗口
- **单调栈/队列**: 维护递增/递减性
- **哈希表**: O(1) 查找
- **前缀和**: 快速求区间和
- **位运算**: 高效的数学运算

### 3. 时间管理
- 思考: 3-5 分钟
- 编码: 10-15 分钟
- 测试: 2-3 分钟
- 优化: 2-3 分钟

---

## 📚 推荐资源

### 书籍
- 《剑指 Offer》
- 《程序员代码面试指南》
- 《C++ Primer》
- 《Effective C++》
- 《STL 源码剖析》

### 在线平台
- LeetCode: https://leetcode.cn/
- 牛客网: https://www.nowcoder.com/
- HackerRank: https://www.hackerrank.com/

### 视频课程
- Bilibili: 代码随想录
- YouTube: Back To Back SWE

---

**下一模块**: [模块 2: 深度学习模型与框架](./module_2_deep_learning.md)
