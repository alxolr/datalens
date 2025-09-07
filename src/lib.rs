use std::ops::{Add, Mul, Sub};

pub trait Interface:
    Sub<Output = Self> + Add<Output = Self> + Mul<Output = Self> + PartialOrd + Clone + Into<f64>
{
}

impl Interface for f64 {}

pub struct DataLens<T>
where
    T: Interface,
{
    data: Vec<T>,
}

pub trait Metrics<T> {
    fn mean(&self) -> f64;
    fn standard_error(&self) -> f64;
    fn median(&self) -> f64;
    fn variance(&self) -> f64;
    fn kurtosis(&self) -> f64;
    fn skewness(&self) -> f64;
    fn maximum(&self) -> T;
    fn minimum(&self) -> T;
    fn range(&self) -> T;
    fn quartile(&self, idx: usize) -> f64;
    fn decile(&self, idx: usize) -> f64;
}

impl<T> DataLens<T>
where
    T: Interface,
{
    pub fn new(data: Vec<T>) -> Self {
        let mut ordered_data = data;
        ordered_data.sort_by(|a, b| a.partial_cmp(b).unwrap());

        DataLens { data: ordered_data }
    }
}

impl<T> Metrics<T> for DataLens<T>
where
    T: Interface,
{
    fn mean(&self) -> f64 {
        let length = self.data.len();
        if length == 0 {
            return 0.0;
        }
        let sum: f64 = self.data.iter().map(|x| x.clone().into()).sum();

        sum / length as f64
    }

    fn standard_error(&self) -> f64 {
        let length = self.data.len();
        if length == 0 {
            return 0.0;
        }
        let variance = self.variance();
        variance / length as f64
    }

    fn median(&self) -> f64 {
        let length = self.data.len();
        if length == 0 {
            return 0.0;
        }
        if length % 2 == 0 {
            let mid_right = length / 2;
            let mid_left = mid_right - 1;
            let median =
                (self.data[mid_left].clone().into() + self.data[mid_right].clone().into()) / 2.0;
            median
        } else {
            let mid = length / 2;
            self.data[mid].clone().into()
        }
    }

    fn variance(&self) -> f64 {
        let length = self.data.len();
        if length == 0 {
            return 0.0;
        }
        let mean = self.mean();
        let var: f64 = self
            .data
            .iter()
            .map(|x| {
                let val: f64 = x.clone().into();
                (val - mean).powi(2)
            })
            .sum();

        var / length as f64
    }

    fn kurtosis(&self) -> f64 {
        let mean = self.mean();
        let length = self.data.len() as f64;
        let variance = self.variance();

        let fourth_moment = self
            .data
            .iter()
            .map(|x| {
                let val: f64 = x.clone().into();
                (val - mean).powi(4)
            })
            .sum::<f64>()
            / length as f64;

        let lengths =
            ((length) * (length + 1.0)) / ((length - 1.0) * (length - 2.0) * (length - 3.0));

        let m3 = 3.0 * ((length - 1.0).powf(2.0)) / ((length - 2.0) * (length - 3.0));

        let kurtosis = lengths * (fourth_moment / variance.powf(4.0)) - m3;

        kurtosis
    }

    fn skewness(&self) -> f64 {
        let length = self.data.len();
        if length == 0 {
            return 0.0;
        }
        let mean = self.mean();
        let m2 = self.variance();
        let m3: f64 = self
            .data
            .iter()
            .map(|x| {
                let val: f64 = x.clone().into();
                (val - mean).powf(3.0)
            })
            .sum();
        m3 / length as f64 / m2.powf(1.5)
    }

    fn maximum(&self) -> T {
        self.data.last().expect("DataLens contains no data").clone()
    }

    fn minimum(&self) -> T {
        self.data
            .first()
            .expect("DataLens contains no data")
            .clone()
    }

    fn range(&self) -> T {
        let max = self.maximum();
        let min = self.minimum();
        max - min
    }

    fn quartile(&self, idx: usize) -> f64 {
        let length = self.data.len();
        if length == 0 {
            panic!("DataLens contains no data");
        }
        if idx > 3 {
            panic!("Quartile index must be between 1 and 3");
        }
        let rank = (idx as f64 * (length as f64 + 1.0)) / 4.0;
        let rank_int = rank.floor() as usize;
        let rank_frac = rank - rank.floor();
        if rank_int == 0 {
            return self.data[0].clone().into();
        }
        if rank_int >= length {
            return self.data[length - 1].clone().into();
        }
        if rank_frac == 0.0 {
            return self.data[rank_int - 1].clone().into();
        }
        let lower = self.data[rank_int - 1].clone().into();
        let upper = self.data[rank_int].clone().into();

        let quartile = lower + (upper - lower) * rank_frac;

        quartile
    }

    fn decile(&self, idx: usize) -> f64 {
        let length = self.data.len();
        if length == 0 {
            panic!("DataLens contains no data");
        }
        if idx > 9 {
            panic!("Decile index must be between 1 and 9");
        }
        let rank = (idx as f64 * (length as f64 + 1.0)) / 10.0;
        let rank_int = rank.floor() as usize;
        let rank_frac = rank - rank.floor();
        if rank_int == 0 {
            return self.data[0].clone().into();
        }
        if rank_int >= length {
            return self.data[length - 1].clone().into();
        }
        if rank_frac == 0.0 {
            return self.data[rank_int - 1].clone().into();
        }
        let lower = self.data[rank_int - 1].clone().into();
        let upper = self.data[rank_int].clone().into();

        let decile = lower + (upper - lower) * rank_frac;
        decile
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_ok() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        let lens = DataLens::new(data);
        let mean = lens.mean();
        assert_eq!(mean, 3.0);
    }

    #[test]
    fn test_mean_empty() {
        let data: Vec<f64> = vec![];
        let lens = DataLens::new(data);
        let mean = lens.mean();
        assert_eq!(mean, 0.0);
    }

    #[test]
    fn test_standard_error() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lens = DataLens::new(data);
        let se = lens.standard_error();
        let expected = lens.variance() / 5.0;
        assert!((se - expected).abs() < 1e-10);
    }

    #[test]
    fn test_median_odd_even() {
        let data_odd = vec![1.0, 2.0, 3.0];
        let lens_odd = DataLens::new(data_odd);
        assert_eq!(lens_odd.median(), 2.0);

        let data_even = vec![1.0, 2.0, 3.0, 4.0];
        let lens_even = DataLens::new(data_even);
        assert_eq!(lens_even.median(), 2.5);
    }

    #[test]
    fn test_variance() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lens = DataLens::new(data);
        let var = lens.variance();
        assert!((var - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_kurtosis_skewness() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lens = DataLens::new(data);
        let kurt = lens.kurtosis();
        let skew = lens.skewness();

        println!("Kurtosis: {}", kurt);
        println!("Skewness: {}", skew);

        // For a uniform distribution, kurtosis and skewness are known values
        assert!(kurt.abs() < 1.0);
        assert!(skew.abs() < 1.0);
    }

    #[test]
    fn test_maximum_minimum_range() {
        let data = vec![3.0, 1.0, 4.0, 2.0, 5.0];
        let lens = DataLens::new(data);
        assert_eq!(lens.maximum(), 5.0);
        assert_eq!(lens.minimum(), 1.0);
        assert_eq!(lens.range(), 4.0);
    }

    #[test]
    fn test_quartile() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let lens = DataLens::new(data);
        let q1 = lens.quartile(1);
        let q2 = lens.quartile(2);
        let q3 = lens.quartile(3);
        assert!(q1 >= 1.0 && q1 <= 3.0);
        assert_eq!(q2, lens.median());
        assert!(q3 >= 3.0 && q3 <= 5.0);
    }

    #[test]
    fn test_decile() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let lens = DataLens::new(data);
        for i in 1..10 {
            let d = lens.decile(i);
            assert!(d >= 1.0 && d <= 10.0);
        }
    }
}
