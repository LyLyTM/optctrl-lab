# optctrl-lab

Mô hình đồ chơi **exact bằng phân số** (`fractions.Fraction`, thư viện
chuẩn thuần) về **tương đương giữa cách tiếp cận trực tiếp (direct) và
gián tiếp (indirect)** trong điều khiển tối ưu không ràng buộc với động
lực bậc hai: rời rạc hoá rồi tối ưu (hệ KKT) so với tối ưu rồi rời rạc
hoá hệ Pontryagin, ánh xạ covector giữa nhân tử KKT và biến đồng trạng
thái (costate), và tính symplectic của sơ đồ số.

Lấy cảm hứng **chỉ từ abstract** của arXiv:2612.39265 — *On the
equivalence between direct and indirect approaches for unconstrained
optimal control problems of second order systems* (Michael Konopik,
Sigrid Leyendecker, Sofya Maslovskaya, Sina Ober-Blöbaum, Rodrigo T.
Sato Martín de Almagro, nộp 23/12/2026): các lớp cặp direct/indirect
tương đương được suy ra cho bài toán điều khiển tối ưu không ràng buộc
với động lực là phương trình vi phân thường bậc hai tổng quát (SODE)
hoặc phương trình Euler–Lagrange điều khiển bằng lực (FCEL), qua khung
control Lagrangian và cơ học rời rạc; lớp direct được định nghĩa qua
"tuyến tính hoá costate" của discrete control Lagrangian và tính
"reconstructible", kèm nguyên lý ánh xạ covector tổng quát (CMP); lớp
direct là **tập con thực sự** của lớp indirect symplectic bảo toàn dạng
symplectic của dòng trạng thái–đồng trạng thái; ví dụ xây dựng gồm họ
xấp xỉ Runge–Kutta s-stage tổng quát.

> Lab này **không** tái lập chứng minh hay xây dựng của bài báo. Nó
> hình thức hoá các cơ chế xung quanh bằng số exact trên một bài toán
> tuyến tính–bậc hai đồ chơi để kiểm chứng: khi nào direct và indirect
> bằng nhau *đến từng chữ số hữu tỷ*, điều gì phá vỡ tương đương, và
> sơ đồ symplectic nào nằm ngoài họ direct.

## Mô hình

Bài toán đồ chơi: `q'' = -q + u`, cực tiểu hoá
`∫(q² + u²)/2 dt + (q(T)² + v(T)²)/2`, `q(0)=1, v(0)=0`, `T=2`.
Họ sơ đồ partitioned một tham số `θ ∈ [0,1]`:

- `q_{k+1} - q_k = h[(1-θ)v_k + θ v_{k+1}]`
- `v_{k+1} - v_k = h[-(θ q_k + (1-θ) q_{k+1}) + u_k]`
- chi phí rời rạc `Σ h/2 (q̄_k² + u_k²)`, `q̄_k = γ q_k + (1-γ) q_{k+1}`

Direct: giải hệ KKT của bài toán rời rạc. Indirect: rời rạc hoá hệ
Hamilton Pontryagin `q'=v, v'=-q-λv, λq'=-q+λv, λv'=-λq, u=-λv` bằng
cùng trọng số θ, điều kiện ngang `λq(T)=q(T), λv(T)=v(T)`. Mọi hệ
tuyến tính giải exact bằng khử Gauss trên `Fraction`.

## Phát hiện chính (benchmark 11 bảng, 19 test)

1. **Tương đương exact trên cả họ θ:** với `γ = θ` (điểm cầu phương
   chi phí khớp trọng số sơ đồ), direct và indirect cho nghiệm
   `q, v, u` **bằng nhau đúng 0** tại mọi `θ ∈ {0, 1/4, 1/2, 3/4, 1}`,
   cả khi bỏ chi phí cuối (điều kiện ngang tự do). θ=0/1 là hai biến
   thể symplectic Euler, θ=1/2 là implicit midpoint.
2. **Cầu phương lệch phá tương đương:** `γ ≠ θ` cho chênh lệch
   `max|Δq|` 0,005–0,020 tại `h=1/4` (lớn nhất θ=1, γ=0: 0,0198) —
   tương đương là tính chất của *cặp* (động lực, chi phí), không phải
   của riêng sơ đồ động lực. Lệch θ giữa hai phía cũng vậy: census
   5×5 chỉ đường chéo bằng 0, góc (0,1) lệch 0,184.
3. **Explicit Euler hai phía không tương đương:** indirect explicit
   Euler so với indirect symplectic (θ=1) lệch `max|Δq|` =
   0,354/0,156/0,070 tại `h=1/2, 1/4, 1/8` — thu hẹp cỡ O(h) nhưng
   không bao giờ bằng 0; sơ đồ không symplectic không có đối tác
   direct trong họ này.
4. **Tập con thực sự — chứng nhân leapfrog:** indirect leapfrog
   (hợp Strang θ=1 rồi θ=0, symplectic, bậc hai) không trùng bất kỳ
   θ nào: lệch `max|Δq|` nhỏ nhất 0,0116 so với midpoint, tới 0,101
   so với θ=0. Lớp indirect symplectic lớn hơn họ direct thật.
5. **Census symplectic:** det Jacobian một bước tại `h=1/4`: explicit
   Euler 17/16 (năng lượng ×429 sau 100 bước), implicit Euler 16/17
   (×0,0023), symplectic Euler A/B, midpoint, Gauss-2 đều đúng 1
   (năng lượng dao động bị chặn / bảo toàn exact), RK4
   37748609/37748736 < 1 (×0,99966 — trôi chậm nhưng chắc), Radau-2
   9280/9281. Điều kiện RK symplectic `b_i a_ij + b_j a_ji = b_i b_j`:
   defect midpoint 0, trapezoidal 1/4 (symplectic cho Hamiltonian bậc
   hai nhưng không phải RK symplectic tổng quát), RK4 1/9, Radau-2
   1/16, Euler hai phía 1.
6. **Ánh xạ covector phụ thuộc cách viết bài toán:** nhân ràng buộc
   động lực với 4 (hay 1/4) không đổi nghiệm exact nhưng nhân tử KKT
   chia đúng 4 (nhân đúng 4); tại θ=1, `λv_k = -mult_v[k]` exact ở
   thang chuẩn, còn `λq_0 = 1,284` khác `-mult_q[0] = 1,113` — ánh xạ
   là tổ hợp dịch chỉ số, không phải đổi dấu đơn giản.
7. **Reconstructible:** chi phí điều khiển `(r/2)u²` cho điểm dừng duy
   nhất `u = λv/r` khi `r > 0` (độ nhạy 1/r: r=1/100, λv=3/10 cho
   u=30); `r = 0` (chi phí tuyến tính theo u) không có điểm dừng hữu
   hạn khi `λv ≠ 0` — chế độ bang-bang kỳ dị, không reconstructible.
8. **Giảm chấn (SODE tổng quát) phá symplectic:** thêm `-δv` vào động
   lực, det một bước θ tại `h=1/4, δ=1/2` là 8/9 (θ=0), ≈0,884
   (θ=1/2), 7/8 (θ=1) — mọi θ đều < 1, trong khi δ=0 (dạng FCEL) det
   đúng 1 mọi θ. Cấu trúc Euler–Lagrange là điều kiện thật, không
   phải trang trí.
9. **Chi phí rời rạc có thể "ăn gian":** θ<1/2 cho chi phí rời rạc
   *thấp hơn* giá trị tối ưu thật ở h vừa (θ=1/4, h=1/4: J=0,6211 <
   0,6242 của midpoint mịn) vì cầu phương lệch đánh giá thấp chi phí;
   θ>1/2 vượt lên trên; midpoint hội tụ từ trên, bậc hai
   (0,62477 → 0,62427 → 0,62423).

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 benchmarks/run_benchmarks.py
```

## English summary

Exact rational (`fractions.Fraction`, standard library only) toy model
of direct vs indirect optimal control for second-order dynamics,
inspired only by the abstract of arXiv:2612.39265. On a linear-quadratic
toy problem, a one-parameter theta family of partitioned schemes has
direct (KKT) and indirect (Pontryagin) solutions that agree *exactly*
when the cost quadrature weight matches theta; mismatched quadrature,
explicit Euler, or a symplectic leapfrog scheme outside the family all
break the equivalence by quantified amounts. Includes a symplecticity
census (Jacobian determinants, energy drift, RK symplectic condition),
covector mapping under constraint rescaling, reconstructibility of
quadratic vs linear control cost, and damping breaking symplecticity.

## Giấy phép

MIT — xem `LICENSE`.
