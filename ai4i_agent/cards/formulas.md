# Knowledge Card: Công thức & Bài giải mẫu (Giáo trình Mạng truyền thông công nghiệp)

> Nguồn kiểm chứng trực tiếp từ `Buoc_E_chunks_hoan_chinh` (15 chunk `cong_thuc` + 10 chunk `bai_giai_mau`).

## 0. Bảng tra nhanh công thức & hàm python_calc

| Chủ đề | Công thức / Quy ước | Hàm `python_calc` | Trang sách |
|---|---|---|---|
| Thời gian bit & tốc độ bit | `T_B = 1/v ; v = f·n` | `t_bit(v_bps)` | 18 (`c0040`) |
| Thời gian lan truyền | `T_S = l/(k·c) ≈ l/200_000_000` (`k=0,67`) | `t_prop(length_m, k=0.67)` | 19 (`c0041`) |
| Điều kiện CSMA/CD | `l·v < 10^8·n` (`n` = chiều dài khung bit) | `csma_cd_max_len(v_bps, n_bits)` | 64, 228 (`c0136`) |
| Điều kiện CSMA/CA | `l·v < 10^8` (`T_B > 2T_S`) | `csma_ca_max_len(v_bps)` | 65 (`c0140`) |
| Thời gian trung bình giữa lỗi | `T_MTBF = n/(v·R)` | `mtbf_seconds(n_bits, v_bps, ber)` | 68 (`c0146`) |
| Hiệu suất truyền dữ liệu | `E = m·(1-p)^n / n` | `efficiency_e(m_data_bits, n_total_bits, ber)` | 69 (`c0149`) |
| Parity 1 chiều & 2 chiều | Chẵn/lẻ; parity 2D có `d_H = 4` | `parity(bits, mode)` / `parity_2d(rows)` / `hamming_distance(a, b)` | 70–72 (`c0155`, `c0162`) |
| CRC (đa thức nhị phân) | Thêm `deg(G)` bit `0` vào `I`, chia XOR cho `G` | `crc_remainder(data, poly, pad=False)` / `crc_verify(rx, poly)` | 73–74 (`c0169`) |
| Nhồi bit (Bit Stuffing) | Sau `n=5` bit `1` liên tiếp chèn `0` | `bit_stuff(bits, n=5)` / `bit_destuff(bits, n=5)` | 75 (`c0172`) |
| Điện áp chế độ chung RS-485 | `V_CM = (V_A + V_B)/2` | `(v_a + v_b) / 2` | 84–85 (`c0197`) |
| Khẩu độ số sợi quang | `sin(phi) = sqrt(n1^2 - n2^2)` | `fiber_na(n1, n2)` | 108 (`c0264`) |
| Nyquist & Shannon | `2·H·log2(X)` và `H·log2(1 + S/N)` | `nyquist_rate(bw_hz, X)` / `shannon_capacity(bw_hz, snr)` | 102–103 (`c0245`) |
| Chu kỳ bus AS-i | `so_buc_dien * 25 bit * 6 us` (31 slave -> 33 bức điện -> 4,95 ms) | `asi_cycle_ms(num_telegrams)` | 210 (`c0499`) |
| Hiệu suất Ethernet & BEB | `1/(1 + 2·e·v·l/(c·n))` ; `p(i) = p(i-1)/2^(i-1)` | `ethernet_efficiency(l, v, n)` / `beb_collision_prob(i)` | 230 (`c0543`) |

## 1. Bảng tra chi tiết 15 nhóm công thức trong giáo trình

### `c0040` — Chương 2: Cơ sở kỹ thuật › 2.1 Các khái niệm cơ bản › 2.1.2 Truyền thông, truyền dữ liệu và truyền tín hiệu › Thời gian bit/Chu kỳ bit (tr. in 18, 18)
- **Mô tả:** Công thức tính thời gian bit T_B: bằng nghịch đảo của tốc độ truyền v (hay tần số f).
- **Số công thức khối:** 2

#### Thời gian bit/Chu kỳ bit

Trong việc phân tích, đánh giá tính năng thời gian của một hệ thống truyền thông thì thời gian bit là một giá trị hay được dùng. *Thời gian bit* hay *chu kỳ bit* được định nghĩa là thời gian trung bình cần thiết để chuyển một bit, hay chính bằng giá trị nghịch đảo của tốc độ truyền tải:

$$T_B = 1/v$$

$$T_B = 1/f, \text{ trường hợp } n = 1$$

### `c0041` — Chương 2: Cơ sở kỹ thuật › 2.1 Các khái niệm cơ bản › 2.1.2 Truyền thông, truyền dữ liệu và truyền tín hiệu › Thời gian lan truyền tín hiệu (tr. in 19, 19)
- **Mô tả:** Công thức tính thời gian lan truyền tín hiệu T_S từ chiều dài đường truyền l, hệ số vận tốc k và tốc độ ánh sáng c. Công thức tính hệ số vận tốc k theo hằng số điện môi, và giá trị thời gian lan truyền T_S (giây) bằng chiều dài (mét) chia 200.000.000.
- **Số công thức khối:** 3

#### Thời gian lan truyền tín hiệu

Thời gian lan truyền tín hiệu là thời gian cần để một tín hiệu phát ra từ một đầu dây lan truyền tới đầu dây khác, phụ thuộc vào chiều dài và cấu tạo dây dẫn. Tốc độ lan truyền tín hiệu chính là tốc độ truyền sóng điện từ. Tuy nhiên, trong môi trường kim loại hoặc sợi quang học, giá trị này sẽ nhỏ hơn tốc độ truyền sóng điện từ hay tốc độ ánh sáng trong môi trường chân không. Ta có:

$$T_S = l/(k*c), \text{ với}$$

| | |
|---|---|
| $T_S$ | là thời gian lan truyền tín hiệu, |
| $l$ | là chiều dài dây dẫn, |
| $c$ | là tốc độ ánh sáng trong chân không (300.000.000m/s) và |
| $k$ | biểu thị hệ số giảm tốc độ truyền, được tính theo công thức: |

$$k = \frac{1}{\sqrt{\varepsilon}}, \text{ với } \varepsilon \text{ là hằng số điện môi của lớp cách ly}$$

Đối với các loại cáp có lớp bọc cách ly là Polyethylen với hằng số điện môi $\varepsilon = 2.3$, ta có hệ số $k \approx 0.67$. Hệ số này cũng đúng với môi trường truyền là cáp quang và thường được dùng một cách tổng quát để tính toán giá trị tương đối của thời gian lan truyền tín hiệu trong nhiều phép đánh giá. Như vậy $T_S$ sẽ chỉ còn phụ thuộc vào chiều dài dây dẫn:

$$T_S \text{ (giây)} = l \text{ (mét)}/200.000.000$$

Lưu ý rằng, thời gian lan truyền tín hiệu không có quan hệ trực tiếp với tốc độ truyền thông. Tuy nhiên, tính năng thời gian của một hệ thống truyền thông phụ thuộc cả vào hai thông số này, trong khi một số phương pháp truyền thông đòi hỏi sự trao đổi ràng buộc giữa chúng. Ví dụ, ta không thể đồng thời tăng chiều dài dây dẫn và tốc độ truyền thông một cách tùy ý.

### `c0136` — Chương 2: Cơ sở kỹ thuật › 2.5 Truy nhập bus › 2.5.5 CSMA/CD › Điều kiện ràng buộc (tr. in 64, 64)
- **Mô tả:** Điều kiện ràng buộc của CSMA/CD: thời gian gửi bức điện phải lớn hơn hai lần thời gian lan truyền, dẫn tới quan hệ giữa chiều dài cáp l, tốc độ truyền v và chiều dài bức điện n (l·v < 100.000.000·n).
- **Số công thức khối:** 3

#### Điều kiện ràng buộc

Khả năng thực hiện phương pháp CSMA/CD bị hạn chế bởi một điều kiện ràng buộc giữa chiều dài dây dẫn, tốc độ truyền thông và chiều dài bức điện. Chỉ khi một trạm phát hiện được xung đột xảy ra trong khi bức điện chưa gửi xong mới có khả năng hủy bỏ bức điện (có thể chỉ đơn giản bằng cách không gửi tiếp cờ hiệu kết thúc). Còn nếu bức điện đã được gửi đi xong rồi mới phát hiện xảy ra xung đột thì đã quá muộn, một trạm khác có thể đã nhận được và xử lý bức điện với nội dung sai lệch.

Trong trường hợp xấu nhất hai trạm cùng gửi thông tin có thể ở hai đầu của dây dẫn, trạm thứ hai chỉ gửi điện trước khi tín hiệu từ trạm thứ nhất tới một chút. Tín hiệu bị xung đột xảy ra ở đây phải mất thêm một khoảng thời gian nữa đúng bằng thời gian lan truyền tín hiệu $T_S$ mới quay trở lại tới trạm thứ nhất. Như vậy điều kiện thực hiện phương pháp CSMA/CD là thời gian gửi một bức điện phải lớn hơn hai lần thời gian lan truyền tín hiệu, tức:

$$(\text{Chiều dài bức điện } n \;/\; \text{Tốc độ truyền } v) > 2T_S$$

$$\Leftrightarrow n/v > 2l/(0{,}66*300.000.000),$$

với $l$ là chiều dài dây dẫn và hệ số $k = 0{,}67$

$$\Leftrightarrow lv < 100.000.000n$$

Đây chính là điều kiện ràng buộc trong việc nâng cao tốc độ và tăng chiều dài dây dẫn. Ví dụ đối với một mạng Fast Ethernet (100Mbit/s) có chiều dài 100m thì một bức điện không thể ngắn hơn 100 bit. Hệ quả của điều kiện ràng buộc này là hiệu suất truyền thông sẽ rất thấp nếu như dữ liệu cần trao đổi không lớn. Một lần nữa, ta thấy rằng phương pháp này không thích hợp lắm cho các hệ thống mạng cấp thấp.

### `c0140` — Chương 2: Cơ sở kỹ thuật › 2.5 Truy nhập bus › 2.5.6 CSMA/CA › Điều kiện ràng buộc (tr. in 65, 66)
- **Mô tả:** Điều kiện ràng buộc của CSMA/CA: thời gian bit phải lớn hơn hai lần thời gian lan truyền, dẫn tới l·v < 100.000.000.
- **Số công thức khối:** 3

#### Điều kiện ràng buộc

Điều kiện để thực hiện theo cơ chế trên là mỗi trạm đều phải nhận được tín hiệu phản hồi tương ứng với bit vừa gửi, trước khi gửi một bit tiếp theo, như vậy mới có khả năng dừng lại kịp thời khi xảy ra xung đột cũng như để bit tiếp theo không bị ảnh hưởng. Như vậy, thời gian bit $T_B$ phải lớn hơn hai lần thời gian lan truyền tín hiệu $T_S$, hay là:

$$1/v > 2T_S, \text{ với } v \text{ là tốc độ truyền}$$

$$\Leftrightarrow 1/v > 2l/(0{,}67*300.000.000)$$

$$\Leftrightarrow lv < 100.000.000$$

với $l$ là chiều dài dây dẫn và hệ số $k = 0{,}67$. Ví dụ, với tốc độ truyền là 1Mbit/s thì chiều dài dây dẫn phải nhỏ hơn 100m. Rõ ràng, điều kiện ràng buộc ở đây tuy ngặt nghèo hơn so với ở phương pháp CSMA/CD, nhưng không liên quan tới chiều dài tối thiểu của một bức điện.

### `c0146` — Chương 2: Cơ sở kỹ thuật › 2.6 Bảo toàn dữ liệu › 2.6.1 Đặt vấn đề › Thời gian trung bình giữa hai lần lỗi (tr. in 68, 68)
- **Mô tả:** Công thức tính thời gian trung bình giữa hai lần lỗi T_MTBF từ chiều dài bức điện n, tốc độ truyền v và tỉ lệ lỗi còn lại R.
- **Số công thức khối:** 1

#### Thời gian trung bình giữa hai lần lỗi

Tỉ lệ lỗi còn lại là một thông số tương đối khó hình dung, vì vậy trong thực tế người ta hay xét tới thời gian trung bình giữa hai lần lỗi $T_{MTBF}$ (*MTBF = Mean Time Between Failures*). Thông số này có liên quan chặt chẽ tới giá trị tỉ lệ lỗi còn lại:

$$T_{MTBF} = n/(v*R),$$

với $n$ là chiều dài bức điện tính bằng bit và $v$ là tốc độ truyền tính bằng bit/s. Giả sử một bức điện có chiều dài $n$ = 100 bit được truyền liên tục với tốc độ 1200 bit/s, quan hệ giữa tỉ lệ bit lỗi và thời gian trung bình giữa hai lần lỗi sẽ được thể hiện như sau:

| *R* | $T_{MTBF}$ |
|---|---|
| $10^{-6}$ | 1 ngày |
| $10^{-10}$ | 26 năm |
| $10^{-14}$ | 260 000 năm |

### `c0149` — Chương 2: Cơ sở kỹ thuật › 2.6 Bảo toàn dữ liệu › 2.6.1 Đặt vấn đề › Hiệu suất truyền dữ liệu (tr. in 69, 69)
- **Mô tả:** Công thức tính hiệu suất truyền dữ liệu E từ số bit dữ liệu m, chiều dài bức điện n và xác suất lỗi bit p.
- **Số công thức khối:** 1

#### Hiệu suất truyền dữ liệu

Hiệu suất truyền dữ liệu *E* là một thông số đặc trưng cho việc sử dụng hiệu quả các bức điện phục vụ chức năng bảo toàn dữ liệu, được tính bằng tỉ lệ số bit mang thông tin nguồn (bit dữ liệu) không bị lỗi trên toàn bộ số bit được truyền. Ta có:

$$E = m\,(1-p)^n/n$$

| | |
|---|---|
| $m$ - | Số lượng bit dữ liệu trong mỗi bức điện |
| $n$ - | Chiều dài bức điện |
| $p$ - | Tỉ lệ bit lỗi |

### `c0197` — Chương 2: Cơ sở kỹ thuật › 2.8 Kỹ thuật truyền dẫn › 2.8.1 Phương thức truyền dẫn tín hiệu › Truyền dẫn chênh lệch đối xứng (tr. in 84, 85)
- **Mô tả:** Công thức tính điện áp chế độ chung V_CM của truyền dẫn chênh lệch, gồm điện áp lệch V_OS, nhiễu V_NOISE và chênh lệch điện thế đất V_GPD.
- **Số công thức khối:** 1

Bốn thông số sau đây chiếm vai trò quan trọng trong phương thức truyền dẫn chênh lệch đối xứng, như được minh họa trên *Hình 2.32* và *Hình 2.33*:

- $V_{OD}$: *Điện áp chênh lệch đầu ra* của bộ kích thích qua trở đầu cuối (giữa hai dây A và B), còn được gọi là điện áp đầu cuối (*termination voltage*) $V_T$. $V_{OD}$ không phụ thuộc vào điện áp của đất. Theo chuẩn qui định thì $V_{OD}$ tối thiểu phải đạt 1.5V tại đầu ra của bộ kích thích. Dọc theo đường dây dài, điện áp này sẽ bị suy giảm bởi điện trở DC hoặc bị sai lệch do nhiễu, tuy nhiên bộ thu chỉ cần mức 200mV để có thể xác định trạng thái logic của tín hiệu.
- $V_{OS}$: *Điện áp dịch* của bộ kích thích (*driver's offset voltage*), còn được gọi là *điện áp chế độ chung đầu ra* $V_{OC}$ (*output common mode voltage*). Nó được xác định bằng chênh lệch từ điểm giữa của tải đầu ra so sánh với đất của bộ kích thích. $V_{OC}$ liên quan trực tiếp tới điện áp chế độ chung $V_{CM}$ (*common mode voltage*).
- $V_{CM}$: *Điện áp chế độ chung*, được tính bằng giá trị trung bình của điện áp hai dây, tức là $V_A$ và $V_B$, có kể tới nhiễu và chênh lệch điện áp đất. $V_{CM}$ cũng được tính như sau:

  $$V_{CM} = V_{OS} + V_{NOISE} + V_{GPD}$$

- $V_{GPD}$: *Chênh lệch điện áp đất* (*ground-potential difference*) giữa các trạm trong một hệ thống. Giới hạn cho giá trị này được qui định cụ thể trong mỗi chuẩn.

### `c0245` — Chương 3: Các thành phần hệ thống mạng › 3.1 Phương tiện truyền dẫn (tr. in 102, 103)
- **Mô tả:** Hai công thức tốc độ bit tối đa của kênh truyền theo độ rộng băng thông H: kênh không nhiễu (2H·log2 X) và kênh có nhiễu (H·log2(1+S/N)).
- **Số công thức khối:** 2

## 3.1 Phương tiện truyền dẫn

Môi trường truyền dẫn hay phương tiện truyền dẫn ảnh hưởng lớn tới chất lượng tín hiệu, tới độ bền vững của tín hiệu với nhiễu bên ngoài và tính tương thích điện từ của hệ thống truyền thông. Tốc độ truyền và khoảng cách truyền dẫn tối đa cho phép cũng phụ thuộc vào sự lựa chọn phương tiện truyền dẫn. Ngoài các đặc tính kỹ thuật, các phương tiện truyền dẫn còn khác nhau ở mức độ tiện lợi sử dụng (lắp đặt, đấu dây) và giá thành. Bên cạnh chuẩn truyền dẫn, mỗi hệ thống bus đều có qui định chặt chẽ về chủng loại và các chỉ tiêu chất lượng của môi trường truyền dẫn được phép sử dụng. Tuy nhiên, trong khi qui định về chuẩn truyền dẫn thuộc lớp vật lý thì môi trường truyền dẫn lại nằm ngoài phạm vi đề cập của mô hình qui chiếu OSI.

Nếu không xét tới các đặc điểm riêng biệt của từng hệ thống mạng cụ thể (ví dụ phương pháp truy nhập bus), tốc độ truyền tối đa của một kênh truyền dẫn phụ thuộc vào (độ rộng) băng thông của kênh truyền. Đối với môi trường không có nhiễu, theo thuyết Nyquist thì:

$$\text{Tốc độ bit tối đa (bits/s)} = 2H \log_2 X,$$

trong đó H là băng thông của kênh truyền và X là số mức trạng thái tín hiệu được sử dụng trong mã hóa bit. Đối với các hệ thống mạng truyền thông công nghiệp sử dụng tín hiệu nhị phân, ta có X = 2 và tốc độ bit (tính bằng bit/s) sẽ không bao giờ vượt quá hai lần độ rộng băng thông.

Bên cạnh sự hạn chế bởi băng thông của kênh truyền dẫn, tốc độ truyền tối đa thực tế còn bị giảm đáng kể bởi tác động của nhiễu. Shannon đã chỉ ra rằng, tốc độ truyền bit tối đa của một kênh truyền dẫn có băng thông H (Hz) và tỉ lệ tín hiệu-nhiễu S/N (*signal-to-noise ratio*) được tính theo công thức:

$$\text{Tốc độ bit tối đa (bits/s)} = H \log_2 (1+S/N)$$

Từ các phân tích trên đây, ta có thể thấy rằng độ rộng băng thông và khả năng kháng nhiễu là hai yếu tố quyết định tới chất lượng của đường truyền. Bên cạnh đó, khoảng cách truyền tối đa phụ thuộc vào độ suy giảm của tín hiệu trên đường truyền.

Trong kỹ thuật truyền thông nói chung cũng như truyền thông công nghiệp nói riêng, người ta sử dụng các phương tiện truyền dẫn sau:

### `c0262` — Chương 3: Các thành phần hệ thống mạng › 3.1 Phương tiện truyền dẫn › 3.1.3 Cáp quang (tr. in 107, 108)
- **Mô tả:** Điều kiện về góc α để ánh sáng phản xạ tại mặt tiếp xúc giữa hai vật liệu có hệ số khúc xạ n1 và n2 (cáp quang).
- **Số công thức khối:** 1

### 3.1.3 Cáp quang

Cáp quang được sử dụng trong các lĩnh vực ứng dụng đòi hỏi tốc độ truyền tải rất cao, phạm vi truyền dẫn lớn hoặc trong các môi trường làm việc chịu tác động mạnh của nhiễu. Với kỹ thuật tiên tiến hiện nay, các loại cáp quang có thể đạt tới tốc độ truyền 20Gbit/s. Các hệ thống được lắp đặt thông thường có tốc độ truyền khoảng vài Gbit/s. Sự suy giảm tín hiệu ở đây rất nhỏ, vì vậy chiều dài cáp dẫn có thể tới hàng chục, thậm chí hàng trăm kilomét mà không cần một bộ lặp hay một bộ khuếch đại tín hiệu.

Một ưu điểm lớn của cáp quang là tính năng kháng nhiễu cũng như tính tương thích điện-từ. Cáp quang không chịu tác động của nhiễu ngoại cảnh như trường điện từ, sóng vô tuyến. Ngược lại, bản thân cáp quang cũng hầu như không bức xạ nhiễu ra môi trường xung quanh, vì thế không ảnh hưởng tới hoạt động của các thiết bị khác. Bên cạnh đó, sử dụng cáp quang cũng nâng cao độ bảo mật của thông tin được truyền. Thực tế rất khó có thể gắn bí mật các thiết bị nghe trộm đường truyền mà không gây ra sụt giảm tín hiệu một cách đột ngột. Với các thiết bị kỹ thuật đặc biệt người ta có thể dễ dàng xác định được vị trí bị can thiệp.

Nguyên tắc làm việc của cáp quang dựa trên hiện tượng phản xạ toàn phần của ánh sáng tại bề mặt tiếp xúc giữa hai vật liệu có hệ số khúc xạ n<sub>1</sub> và n<sub>2</sub> khác nhau thỏa mãn điều kiện:

$$\alpha \ge \arctan\left(\frac{n_1}{n_2}\right)$$

với $\alpha$ là góc lệch của tia ánh sáng tới so với đường trực giao, như *Hình 3.7* minh họa. Thông thường $n_1$ được chọn lớn hơn $n_2$ khoảng 1%.

### `c0264` — Chương 3: Các thành phần hệ thống mạng › 3.1 Phương tiện truyền dẫn › 3.1.3 Cáp quang (tr. in 108, 108)
- **Mô tả:** Công thức góc lệch φ của tia sáng so với chiều dọc cáp quang theo hệ số khúc xạ n1 và n2: sin φ = căn(n1² − n2²).
- **Số công thức khối:** 1

Một sợi cáp quang bao gồm một sợi lõi, một lớp bọc và một lớp vỏ bảo vệ. Sợi lõi cũng như lớp bọc có thể được làm bằng thủy tinh hoặc chất dẻo trong suốt. Một tia ánh sáng với góc lệch φ so với chiều dọc cáp dẫn - tính theo công thức sau - sẽ được nắn đi theo một đường rích rắc đều đặn:

$$\sin\varphi = \sqrt{n_1^2 - n_2^2}$$

Nguyên tắc làm việc của cáp quang  được minh họa trên *Hình 3.8*.

### `c0402` — Chương 4: Các hệ thống bus tiêu biểu › 4.2 CAN › 4.2.4 Cấu trúc bức điện › Khung dữ liệu / yêu cầu dữ liệu (tr. in 165, 166)
- **Mô tả:** Đa thức phát G bậc 15 dùng để tính mã CRC của khung dữ liệu CAN.
- **Số công thức khối:** 1

Cấu trúc khung dữ liệu ở CAN được mô tả trên *Hình 4.11*. Khung yêu cầu dữ liệu cũng có cấu trúc tương tự như khung dữ liệu, nhưng không mang dữ liệu và khác với khung dữ liệu ở bit cuối của ô phân xử.

- *Khởi đầu khung* là một bit trội và đánh dấu khởi đầu của một khung dữ liệu hoặc khung yêu cầu dữ liệu. Tất cả các trạm sẽ phải đồng bộ hóa dựa vào bit khởi đầu này.
- *Ô phân xử* được sử dụng là mức ưu tiên của bức điện, quyết định quyền truy nhập bus khi có nhiều thông báo được gửi đi đồng thời. Ô phân xử có chiều dài 12 bit đối với dạng khung chuẩn và 32 bit đối với dạng khung mở rộng, trong đó mã căn cước dài 11 hoặc 29 bit. Bit cuối cùng của ô phân xử được gọi là bit RTR (*Remote* *Transmission Request*), dùng để phân biệt giữa khung dữ liệu (bit trội) và khung yêu cầu dữ liệu (bit lặn).

- *Ô điều khiển* dài 6 bit, trong đó 4 bit cuối mã hóa chiều dài dữ liệu (bit trội = 0, bit lặn = 1). Tùy theo dạng khung là chuẩn hay mở rộng mà ý nghĩa của hai bit còn lại khác nhau một chút.
- *Ô dữ liệu* có chiều dài từ 0..8 byte, trong đó mỗi byte được truyền đi theo thứ tự từ bit có giá trị cao nhất (MSB) đến bit có giá trị thấp nhất (LSB).
- *Ô kiểm soát lỗi CRC* bao gồm 15 bit được tính theo phương pháp CRC và 1 bit lặn phân cách. Dãy bit đầu vào để tính bao gồm bit khởi đầu khung, ô phân xử, ô điều khiển và ô dữ liệu, với đa thức phát

  $$G = X^{15} + X^{14} + X^{10} + X^{8} + X^{7} + X^{4} + X^{3} + 1$$

- *Ô xác nhận ACK* (*Acknowlegment*) gồm 2 bit, được phát đi là các bit lặn. Mỗi trạm nhận được bức điện phải kiểm tra mã CRC, nếu đúng sẽ phát chồng một bit trội trong thời gian nhận được bit ARC đầu tiên (*ARC slot*). Như vậy, một bức điện được truyền chính xác sẽ có một bit ARC trội nằm giữa hai bit lặn phân cách (một bit phân cách CRC và một bit phân cách ACK).
- *Kết thúc khung* được đánh dấu bằng 7 bit lặn.

### `c0499` — Chương 4: Các hệ thống bus tiêu biểu › 4.6 AS-i › 4.6.6 Bảo toàn dữ liệu (tr. in 210, 211)
- **Mô tả:** Tính thời gian chu kỳ bus AS-i: số bức điện × 25 bit × 6 µs/bit, ba trường hợp 33, 34 và 43 bức điện, cho 4,95 ms, 5,1 ms và 6,45 ms.
- **Số công thức khối:** 3

### 4.6.6 Bảo toàn dữ liệu

AS-i sử dụng các bức điện rất ngắn và yêu cầu hiệu suất sử dụng các bức điện rất cao, vì vậy không thực hiện chức năng bảo toàn dữ liệu ở lớp 2 như đa số các hệ thống bus khác. Thay vào đó, lớp 1 chịu trách nhiệm hoàn toàn trong việc kiểm tra lỗi, dựa vào bit chẵn/lẻ kết hợp với phương pháp mã hóa bit hợp lý. Trước hết, trong một chu kỳ bit (6 µs) tín hiệu trên đường truyền được bộ thu lấy mẫu 16 lần. Theo phương pháp điều chế APM mô tả ở phần trên, trong mỗi chu kỳ bit phải có một hoặc hai xung và các xung kề tiếp phải đảo chiều. Chỉ các tín hiệu có dạng này mới được công nhận và giải mã trở lại, ngược lại sẽ được coi là nhiễu và bị loại bỏ. Tiếp theo, mỗi bức điện đều có chiều dài cố định, có bit đầu, bit cuối và được ngăn cách bằng một thời gian nghỉ, vì vậy một số sai lệch nhất định trong tín hiệu cũng sẽ được phát hiện. Cuối cùng, nội dung thông tin sử dụng trong mỗi bức điện (chủ hoặc tớ) được kiểm tra bằng một bit chẵn lẻ.

Mặc dù theo lý thuyết thì khoảng cách Hamming của phương pháp bit chẵn/lẻ chỉ là 2, nhưng tỉ lệ lỗi còn lại (xác xuất một bức điện bị lỗi không phát hiện được) được đánh giá là rất thấp. Ví dụ, ngay cả khi tỉ lệ bit lỗi là 0.0012 (tức khoảng 200 lỗi/s) thì khoảng cách trung bình giữa hai lần lỗi của các bức điện trạm chủ lớn hơn 10 năm.

Mỗi bức điện bị lỗi sẽ phải gửi lại. Vì lý do các bức điện ngắn nên việc gửi lại các bức điện lỗi chỉ gây ảnh hưởng đáng kể tới thời gian chu kỳ bus khi tỉ lệ bit lỗi rất lớn. Ví dụ với 31 trạm tớ, trong trường hợp truyền không có lỗi thì trong một chu kỳ bus có 33 bức điện kể cả 2 bức điện thông báo tham số được trao đổi. Thời gian chu kỳ bus sẽ là:

$$33 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 4.95\ \text{ms}$$

Nếu xuất hiện trung bình một bức điện bị lỗi và phải gửi lại trong mỗi chu kỳ, có nghĩa là vào khoảng 200 lỗi trong một giây, thì chu kỳ bit sẽ kéo dài:

$$34 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 5.1\ \text{ms}$$

Trong trường hợp mười bức điện bị lỗi phải gửi lại trong một chu kỳ, thời gian chu kỳ bus sẽ là:

$$43 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 6.45\ \text{ms}$$

### `c0540` — Chương 4: Các hệ thống bus tiêu biểu › 4.8 Ethernet › 4.8.4 Cấu trúc bức điện (tr. in 228, 229)
- **Mô tả:** Ràng buộc CSMA/CD áp dụng cho Ethernet giữa tốc độ truyền v, chiều dài bức điện n và khoảng cách truyền l: l·v < 100.000.000·n.
- **Số công thức khối:** 1

Mở đầu một khung MAC là 56 bit 0 và 1 luân phiên, tức 7 byte giống nhau có giá trị 55H. Với mã Manchester, tín hiệu tương ứng sẽ có dạng tuần hoàn, được bên nhận sử dụng để đồng bộ nhịp với bên gửi. Như vậy, việc đồng bộ hóa chỉ được thực hiện một lần cho cả bức điện. Ở tốc độ truyền 10 Mbit/s, khoảng thời gian đồng bộ hóa là 5,6µs. Tiếp sau là một byte SFD (*Start of Frame Delimiter*) chứa dãy bit 10101011, đánh dấu khởi đầu khung MAC. Đúng ra, dãy bit mở đầu và byte SFD không thực sự thuộc vào khung MAC.

Theo 802.3, địa chỉ đích và địa chỉ nguồn có thể là 2 hoặc 6 byte, nhưng chuẩn qui định cho truyền dải cơ sở 10 Mbit/s (tức 10BASEx) chỉ sử dụng địa chỉ 6 byte. Bit cao nhất trong địa chỉ đích có giá trị 0 cho các địa chỉ thông thường và giá trị 1 cho các địa chỉ nhóm. Đối với các thông báo gửi cho tất cả các trạm (*broadcast*), tất cả các bit trong địa chỉ đích sẽ là 1.

Có hai loại địa chỉ Ethernet là các địa chỉ cục bộ và các địa chỉ toàn cầu, được phân biệt bởi bit 46 (bit gần cao nhất). Các địa chỉ cục bộ có thể đổ cứng hoặc đặt bằng phần mềm và không có ý nghĩa ngoài mạng cục bộ. Ngược lại, một địa chỉ toàn cầu được IEEE cấp phát, luôn được đổ cứng trong vi mạch để đảm bảo sự thống nhất trên toàn thế giới. Với 46 bit, có thể có tổng cộng $7 \cdot 10^{13}$ địa chỉ toàn cầu, cũng như $7 \cdot 10^{13}$ địa chỉ cục bộ. Tuy nhiên, số lượng các trạm cho phép trong một hệ thống mạng công nghiệp còn phụ thuộc vào kiểu cáp truyền, giao thức phía trên cũng như đặc tính của các thiết bị tham gia mạng.

Một sự khác nhau giữa Ethernet và IEEE 802.3 là ý nghĩa ô tiếp sau phần địa chỉ. Theo đặc tả Ethernet, hai byte này chứa mã giao thức chuyển gói phía trên. Cụ thể, mã 0800H chỉ giao thức IP (*Internet Protocol*) và 0806H chỉ giao thức ARP (*Address Resolution Protocol*). Theo 802.3, ô này chứa số byte dữ liệu (từ 0 tới 1500). Với điều kiện ràng buộc giữa tốc độ truyền $v$ (tính bằng bit/s), chiều dài bức điện $n$ và khoảng cách truyền $l$ (tính bằng mét) của phương pháp CSMA/CD (xem 2.5.5)

$$lv < 100.000.000n,$$

để đảm bảo tốc độ truyền 10 Mbit/s và khoảng cách 2.500m thì một bức điện phải dài hơn 250 bit hay 32 byte. Xét tới cả thời gian trễ qua bốn bộ lặp, chuẩn 802.3 qui định chiều dài khung tối thiểu là 64 byte (51,2µs), không kể phần mở đầu và byte SFD. Như vậy, ô dữ liệu phải có chiều dài tối thiểu là 46 byte. Trong trường hợp dữ liệu thực ngắn hơn 46 byte, ô PAD (*padding*) được sử dụng để lấp đầy.

### `c0541` — Chương 4: Các hệ thống bus tiêu biểu › 4.8 Ethernet › 4.8.4 Cấu trúc bức điện (tr. in 229, 229)
- **Mô tả:** Đa thức phát G(x) bậc 32 dùng để tính mã CRC 32 bit của khung MAC Ethernet.
- **Số công thức khối:** 1

Ô cuối cùng trong khung MAC chứa mã CRC 32 bit với đa thức phát

$$G(x) = x^{32}+x^{26}+x^{23}+x^{22}+x^{16}+x^{12}+x^{11}+x^{10}+x^{8}+x^{7}+x^{5}+x^{4}+x^{2}+x+1$$

Phần thông tin được kiểm soát lỗi bao gồm các ô địa chỉ, ô chiều dài và ô dữ liệu.

### `c0543` — Chương 4: Các hệ thống bus tiêu biểu › 4.8 Ethernet › 4.8.6 Hiệu suất đường truyền và tính năng thời gian thực (tr. in 230, 230)
- **Mô tả:** Công thức hiệu suất đường truyền tối ưu của mạng Ethernet theo các tham số trong đoạn văn: 1/(1 + 2evl/cn).
- **Số công thức khối:** 1

### 4.8.6 Hiệu suất đường truyền và tính năng thời gian thực

Với giả thiết tải tương đối lớn và không thay đổi, hiệu suất đường truyền tối ưu trong mạng Ethernet được xác định theo công thức ([1])

$$\textit{Hiệu suất tối ưu} = \frac{1}{1 + 2evl/cn},$$

với $e$ là giá trị tối ưu cho số khe thời gian tranh chấp trên một khung, $v$ là tốc độ truyền, $l$ là chiều dài dây dẫn, $c$ là tốc độ lan truyền tín hiệu và $n$ là chiều dài trung bình của một khung tính bằng bit. Hiệu suất tối ưu là một giá trị lý tưởng, chỉ đạt được khi đường truyền được sử dụng liên tục và hầu như không có xung đột trên đường truyền. Khi số lượng trạm tăng lên, nếu không có sự điều khiển ở lớp giao thức phía trên thì hiệu suất sẽ giảm đi đáng kể. Trên *Hình 4.44* là đồ thị mô tả quan hệ giữa hiệu suất đường truyền và số lượng trung bình các trạm đồng thời chờ gửi thông tin. Lưu ý, số trạm ghi trên trục hoành không phải là số trạm trong mạng. Hiệu suất thực tế rất khó có thể xác định một cách chính xác cho một cấu hình mạng.

## 2. 10 Bài giải mẫu chuẩn hóa (trích nguyên văn giáo trình)

### `c0146` (tr. in 68, 68)
- **Tóm tắt:** Ví dụ: bức điện n = 100 bit truyền liên tục với v = 1200 bit/s, T_MTBF = n/(v·R): R = 10^-6 → khoảng 1 ngày; R = 10^-10 → khoảng 26 năm; R = 10^-14 → khoảng 260 000 năm.

#### Thời gian trung bình giữa hai lần lỗi

Tỉ lệ lỗi còn lại là một thông số tương đối khó hình dung, vì vậy trong thực tế người ta hay xét tới thời gian trung bình giữa hai lần lỗi $T_{MTBF}$ (*MTBF = Mean Time Between Failures*). Thông số này có liên quan chặt chẽ tới giá trị tỉ lệ lỗi còn lại:

$$T_{MTBF} = n/(v*R),$$

với $n$ là chiều dài bức điện tính bằng bit và $v$ là tốc độ truyền tính bằng bit/s. Giả sử một bức điện có chiều dài $n$ = 100 bit được truyền liên tục với tốc độ 1200 bit/s, quan hệ giữa tỉ lệ bit lỗi và thời gian trung bình giữa hai lần lỗi sẽ được thể hiện như sau:

| *R* | $T_{MTBF}$ |
|---|---|
| $10^{-6}$ | 1 ngày |
| $10^{-10}$ | 26 năm |
| $10^{-14}$ | 260 000 năm |

### `c0151` (tr. in 69, 69)
- **Tóm tắt:** Bài giải mẫu 1 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng (khung 11 bit, 8 bit dữ liệu, p = 10^-3); kết quả E = 0,72.

*Ví dụ 1:*

| | | |
|---|---|---|
| $m$ = | 8 bit | |
| $n$ = | 11 bit | (1 bit đầu + 8 bit dữ liệu + 1 bit chẵn lẻ+ 1 bit cuối) |
| $p$ = | $10^{-3}$ | |

Hiệu suất truyền dữ liệu $E$ = 0,72.

### `c0152` (tr. in 69, 69)
- **Tóm tắt:** Bài giải mẫu 2 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng; kết quả E = 0,325.

*Ví dụ 2:*

| | | |
|---|---|---|
| $m$ = | 8 bit | |
| $n$ = | 24 bit | (4 bit đầu + 8 bit dữ liệu + 8 bit CRC + 4 bit cuối) |
| $p$ = | $10^{-3}$ | |

Hiệu suất truyền dữ liệu $E$ = 0,325.

### `c0153` (tr. in 69, 69)
- **Tóm tắt:** Bài giải mẫu 3 (ví dụ số): tính hiệu suất truyền dữ liệu E bằng E = m(1−p)^n/n với bộ số liệu m, n, p cho trong bảng; kết quả E = 0,413.

*Ví dụ 3:*

| | | |
|---|---|---|
| $m$ = | 8 bit | |
| $n$ = | 19 bit | (4 start bit + 8 bit dữ liệu + 3 bit CRC + 4 stop bit) |
| $p$ = | $10^{-3}$ | |

Hiệu suất truyền dữ liệu $E$ = 0,413.

### `c0155` (tr. in 70, 70)
- **Tóm tắt:** Ví dụ minh hoạ phương pháp bit chẵn lẻ (parity chẵn): cách thêm bit p vào thông tin nguồn.

### 2.6.2 Bit chẵn lẻ (Parity bit)

Bit chẵn lẻ là một phương pháp kiểm tra lỗi đơn giản, được áp dụng rất rộng rãi. Nguyên tắc làm việc được mô tả như sau. Tuỳ theo tổng số các bit 1 trong thông tin nguồn là chẵn hay lẻ mà ta thêm vào một bit thông tin phụ trợ p = 0 hoặc p = 1, gọi là *parity bit*, hay bit chẵn lẻ. Trong trường hợp này, ta cũng gọi là parity bit một chiều. Phương pháp này rất đơn giản và hiệu quả. Giá trị của bit chẵn lẻ p phụ thuộc vào cách chọn:

- Nếu chọn *parity chẵn*, thì p bằng 0 khi tổng số bit 1 là chẵn.
- Nếu chọn *parity lẻ*, thì p bằng 0 khi tổng số bit 1 là lẻ.

Ví dụ dùng parity chẵn:

| | |
|---|---|
| Dãy bit nguyên bản: | 1001101 |
| Dãy bit gửi đi: | 1001101<u>0</u> |

### `c0169` (tr. in 74, 75)
- **Tóm tắt:** Ví dụ tính CRC: đa thức G = x^3+x+1 (dãy bit 1011), thông tin nguồn I = 110101, thêm 3 bit 0 được P = 110101000, chia nhị phân P : G được phần dư R = 111, dãy bit gửi đi D = 110101111; kiểm tra D' : G dư 0 là không lỗi.

#### Ví dụ minh họa

- Thông tin cần truyền I = 110101
- Đa thức qui ước G = 1011 (tức $x^3 + x + 1$)
- Thêm 3 bit 0 vào thông tin nguồn I, ta có P = 110101000
- Chia đa thức P : G theo kiểu nhị phân

```
110101000 | 1011
-1011       | 111101
 01100
 -1011
  01111
  -1011
   01000
   -1011
    001100
     -1011
      0111  <-- Phần dư R
```

- Dãy bit được chuyển đi: D = P + R = 110101111
- Giả sử dữ liệu nhận được là D' = 110101111
- Chia đa thức D' : G

  `110101111 : 1011 = 111101`
  Phần dư `0000` -> Xác suất rất cao là không có lỗi

Một điều đáng chú ý là tuy phương pháp CRC có vẻ như phức tạp, nhưng thực sự việc thực hiện nó lại rất đơn giản. Phép chia đa thức nhị phân ở đây được thực hiện thuần túy bởi các phép trừ không có nhớ - hay chính là các phép logic XOR. Bên cạnh đó chỉ cần các phép sao chép và so sánh bit thông thường.

Như ta thấy, khả năng phát hiện lỗi được đặc trưng qua khoảng cách Hamming phụ thuộc hoàn toàn vào cách chọn đa thức qui ước G. Tuy nhiên, để phương pháp này đạt được hiệu quả tối ưu, cần cân nhắc cả tới quan hệ giữa chiều dài của dãy bit mang thông tin nguồn và bậc của đa thức G. Một cách ký hiệu thường được dùng để chỉ quan hệ này được gọi là *mã (m, n)*, trong đó m là tổng số bit và n là số bit mang dữ liệu. Một cấu trúc bức điện theo tiêu chuẩn DIN 19 244:

| | |
|---|---|
| Tên gọi: | Mã (8i+8, 8i), với i = 1...15 là số byte (octet) của dữ liệu |
| Lớp cấu trúc (format class): | FT2 |
| Đa thức phát: | G = 11100101, tức $x^7 + x^6 + x^5 + x^2 + 1$ |
| Khoảng cách Hamming: | HD = 4 |

### `c0172` (tr. in 75, 76)
- **Tóm tắt:** Ví dụ nhồi bit với n = 5 (như ở CAN-Bus).

### 2.6.5 Nhồi bit (Bit Stuffing)

Nhồi bit (*bit stuffing*) thường không được coi như một phương pháp bảo toàn dữ liệu độc lập, mà thường được sử dụng với mục đích chính là tạo một dãy bit thuận lợi cho việc đóng gói dữ liệu và mã hóa bit. Các bức điện thường dùng một dãy bit đặc biệt làm cờ hiệu khởi đầu và kết thúc, do vậy đòi hỏi trong phần còn lại không được phép xuất hiện mẫu bit này. Bên cạnh đó, trong quá trình mã hóa bit người ta cũng cố gắng triệt tiêu dòng một chiều bằng cách loại bỏ các chuỗi dài bit 1 liên tục. Vì vậy, người ta tìm cách nhồi thêm một số bit vào dãy bit nguyên bản để tránh xuất hiện một chuỗi dài bit 1 liên tục cũng như tránh trùng lặp với một số mẫu bit đặc biệt. Hiệu ứng phụ của cách làm này chính là tạo điều kiện cho bên nhận dễ phát hiện lỗi hơn, ví dụ trong trường hợp mẫu bit đặc biệt xuất hiện trong phần nội dung của bức điện nhận được.

Phương pháp nhồi bit được thực hiện theo nguyên tắc sau:

- Bên gửi: Nếu trong dữ liệu có *n* bits 1 đứng liền nhau thì thêm một bit 0 vào ngay sau đó. Như vậy trong dãy bit được chuyển đi không thể xuất hiện *n*+1 bits 1 đi liền nhau.
- Bên nhận: Nếu phát hiện thấy n bits 1 liền nhau mà bit tiếp theo là 0 thì được tách ra, còn nếu là bit 1 thì dữ liệu chắc chắn bị lỗi.

Ví dụ với n = 5 (như ở CAN-Bus):

- Thông tin nguồn  I  =  0111111
- Thông tin gửi đi  D  =  011111<u>0</u>1
- Nếu thông tin nhận được D' = 011111<u>0</u>1, bên nhận có thể coi xác suất cao không có lỗi, thông tin nguồn I sẽ được hồi phục bằng cách bỏ đi bit 0 đứng sau năm bit 1 (gạch chân).

- Nếu thông tin nhận được D' = 111111<u>0</u>1, qua mẫu bit đặc biệt bên nhận sẽ phát hiện ra lỗi.

### `c0499` (tr. in 210, 211)
- **Tóm tắt:** Bài tính mẫu về thời gian chu kỳ bus AS-i với 33, 34 và 43 bức điện.

### 4.6.6 Bảo toàn dữ liệu

AS-i sử dụng các bức điện rất ngắn và yêu cầu hiệu suất sử dụng các bức điện rất cao, vì vậy không thực hiện chức năng bảo toàn dữ liệu ở lớp 2 như đa số các hệ thống bus khác. Thay vào đó, lớp 1 chịu trách nhiệm hoàn toàn trong việc kiểm tra lỗi, dựa vào bit chẵn/lẻ kết hợp với phương pháp mã hóa bit hợp lý. Trước hết, trong một chu kỳ bit (6 µs) tín hiệu trên đường truyền được bộ thu lấy mẫu 16 lần. Theo phương pháp điều chế APM mô tả ở phần trên, trong mỗi chu kỳ bit phải có một hoặc hai xung và các xung kề tiếp phải đảo chiều. Chỉ các tín hiệu có dạng này mới được công nhận và giải mã trở lại, ngược lại sẽ được coi là nhiễu và bị loại bỏ. Tiếp theo, mỗi bức điện đều có chiều dài cố định, có bit đầu, bit cuối và được ngăn cách bằng một thời gian nghỉ, vì vậy một số sai lệch nhất định trong tín hiệu cũng sẽ được phát hiện. Cuối cùng, nội dung thông tin sử dụng trong mỗi bức điện (chủ hoặc tớ) được kiểm tra bằng một bit chẵn lẻ.

Mặc dù theo lý thuyết thì khoảng cách Hamming của phương pháp bit chẵn/lẻ chỉ là 2, nhưng tỉ lệ lỗi còn lại (xác xuất một bức điện bị lỗi không phát hiện được) được đánh giá là rất thấp. Ví dụ, ngay cả khi tỉ lệ bit lỗi là 0.0012 (tức khoảng 200 lỗi/s) thì khoảng cách trung bình giữa hai lần lỗi của các bức điện trạm chủ lớn hơn 10 năm.

Mỗi bức điện bị lỗi sẽ phải gửi lại. Vì lý do các bức điện ngắn nên việc gửi lại các bức điện lỗi chỉ gây ảnh hưởng đáng kể tới thời gian chu kỳ bus khi tỉ lệ bit lỗi rất lớn. Ví dụ với 31 trạm tớ, trong trường hợp truyền không có lỗi thì trong một chu kỳ bus có 33 bức điện kể cả 2 bức điện thông báo tham số được trao đổi. Thời gian chu kỳ bus sẽ là:

$$33 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 4.95\ \text{ms}$$

Nếu xuất hiện trung bình một bức điện bị lỗi và phải gửi lại trong mỗi chu kỳ, có nghĩa là vào khoảng 200 lỗi trong một giây, thì chu kỳ bit sẽ kéo dài:

$$34 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 5.1\ \text{ms}$$

Trong trường hợp mười bức điện bị lỗi phải gửi lại trong một chu kỳ, thời gian chu kỳ bus sẽ là:

$$43 \times 25\ \text{bit} \times 6\mu s/\text{bit} = 6.45\ \text{ms}$$

### `c0540` (tr. in 228, 229)
- **Tóm tắt:** Ví dụ: Ethernet 10 Mbit/s, khoảng cách truyền 2.500 m; từ điều kiện CSMA/CD l·v < 10^8·n suy ra bức điện phải dài hơn 250 bit (32 byte); tính cả thời gian trễ qua bốn bộ lặp, chuẩn 802.3 qui định chiều dài khung tối thiểu 64 byte (51,2 µs), ô dữ liệu tối thiểu 46 byte, thiếu thì lấp bằng PAD.

Mở đầu một khung MAC là 56 bit 0 và 1 luân phiên, tức 7 byte giống nhau có giá trị 55H. Với mã Manchester, tín hiệu tương ứng sẽ có dạng tuần hoàn, được bên nhận sử dụng để đồng bộ nhịp với bên gửi. Như vậy, việc đồng bộ hóa chỉ được thực hiện một lần cho cả bức điện. Ở tốc độ truyền 10 Mbit/s, khoảng thời gian đồng bộ hóa là 5,6µs. Tiếp sau là một byte SFD (*Start of Frame Delimiter*) chứa dãy bit 10101011, đánh dấu khởi đầu khung MAC. Đúng ra, dãy bit mở đầu và byte SFD không thực sự thuộc vào khung MAC.

Theo 802.3, địa chỉ đích và địa chỉ nguồn có thể là 2 hoặc 6 byte, nhưng chuẩn qui định cho truyền dải cơ sở 10 Mbit/s (tức 10BASEx) chỉ sử dụng địa chỉ 6 byte. Bit cao nhất trong địa chỉ đích có giá trị 0 cho các địa chỉ thông thường và giá trị 1 cho các địa chỉ nhóm. Đối với các thông báo gửi cho tất cả các trạm (*broadcast*), tất cả các bit trong địa chỉ đích sẽ là 1.

Có hai loại địa chỉ Ethernet là các địa chỉ cục bộ và các địa chỉ toàn cầu, được phân biệt bởi bit 46 (bit gần cao nhất). Các địa chỉ cục bộ có thể đổ cứng hoặc đặt bằng phần mềm và không có ý nghĩa ngoài mạng cục bộ. Ngược lại, một địa chỉ toàn cầu được IEEE cấp phát, luôn được đổ cứng trong vi mạch để đảm bảo sự thống nhất trên toàn thế giới. Với 46 bit, có thể có tổng cộng $7 \cdot 10^{13}$ địa chỉ toàn cầu, cũng như $7 \cdot 10^{13}$ địa chỉ cục bộ. Tuy nhiên, số lượng các trạm cho phép trong một hệ thống mạng công nghiệp còn phụ thuộc vào kiểu cáp truyền, giao thức phía trên cũng như đặc tính của các thiết bị tham gia mạng.

Một sự khác nhau giữa Ethernet và IEEE 802.3 là ý nghĩa ô tiếp sau phần địa chỉ. Theo đặc tả Ethernet, hai byte này chứa mã giao thức chuyển gói phía trên. Cụ thể, mã 0800H chỉ giao thức IP (*Internet Protocol*) và 0806H chỉ giao thức ARP (*Address Resolution Protocol*). Theo 802.3, ô này chứa số byte dữ liệu (từ 0 tới 1500). Với điều kiện ràng buộc giữa tốc độ truyền $v$ (tính bằng bit/s), chiều dài bức điện $n$ và khoảng cách truyền $l$ (tính bằng mét) của phương pháp CSMA/CD (xem 2.5.5)

$$lv < 100.000.000n,$$

để đảm bảo tốc độ truyền 10 Mbit/s và khoảng cách 2.500m thì một bức điện phải dài hơn 250 bit hay 32 byte. Xét tới cả thời gian trễ qua bốn bộ lặp, chuẩn 802.3 qui định chiều dài khung tối thiểu là 64 byte (51,2µs), không kể phần mở đầu và byte SFD. Như vậy, ô dữ liệu phải có chiều dài tối thiểu là 46 byte. Trong trường hợp dữ liệu thực ngắn hơn 46 byte, ô PAD (*padding*) được sử dụng để lấp đầy.

### `c0544` (tr. in 230, 231)
- **Tóm tắt:** Ví dụ: theo thuật toán BEB với 2 trạm chủ, xác suất hai trạm xung đột tới lần thứ 2 là 0,5; lần thứ 3 là 0,5/4 = 0,125; lần thứ 4 là 0,125/8 = 0,015625; tổng quát p(i) = p(i−1)/2^(i−1) với i > 2.

Như vậy, việc tăng tốc độ hoặc khoảng cách truyền đều dẫn tới giảm giá trị hiệu suất tối ưu. Nhưng điều đó không có nghĩa là tăng tốc độ truyền sẽ ảnh hưởng xấu tới tính năng thời gian thực của hệ thống. Lưu ý sự khác nhau giữa hiệu suất sử dụng đường truyền (tối ưu) và tính năng thời gian thực của hệ thống. Mặc dù phương pháp truy nhập bus là ngẫu nhiên, tính năng thời gian thực có thể cải thiện rất nhiều nếu cơ chế giao tiếp của các lớp trên được thiết kế hợp lý. Cụ thể, thông qua cơ chế giao tiếp phía trên các ta có thể bổ sung biện pháp kiểm soát truy nhập và tránh được xung đột. Ví dụ, trong một mạng cấp thấp có thể thực hiện cơ chế giao tiếp chủ/tớ và hỏi tuần tự. Nếu chỉ có một trạm chủ thì việc xảy ra xung đột sẽ không xảy ra, trừ trường hợp có các thông báo đột xuất. Nếu số lượng trạm chủ là 2, ta có thể tính xác suất trường hợp các trạm phải thử nhiều lần sau khi xảy ra xung đột. Theo thuật toán BEB, xác suất hai trạm xung đột tới lần thứ 2 là 0,5, lần thứ 3 là 0,5/4 = 0,125, lần thứ 4 là 0,125/8 = 0,015625,... Tổng quát, khi đã xảy ra xung đột thì xác suất hai trạm lại xung đột tới lần thứ $i$ ($i > 2$) là $p(i) = p(i-1)/2^{i-1}$. Có thể thấy, khi số lượng trạm có thể cùng xung đột nhiều hơn 2 thì việc tính toán sẽ trở nên phức tạp hơn rất nhiều.
