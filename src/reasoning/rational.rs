//! F13 — exact rational arithmetic for the reasoning oracles.
//!
//! A [`Rational`] is always stored in lowest terms with a positive denominator, so two
//! equal values have the same representation and `==` is exact. There is no floating
//! point anywhere in the oracle path: a division that is not exact is a rational, not a
//! rounded `f64`, and the intermediate products are computed in `i128` so a check cannot
//! silently wrap.
//!
//! Limits (see `docs/REASONING_DATA_CONTRACT.md` §5): the numerator and denominator must
//! fit in `i64`. A value that does not fit is `Error::Shape`, never a wrapped value.

use crate::core::{Error, Result};

/// An exact rational `num / den` in lowest terms with `den > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: i64,
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

fn from_i128(num: i128, den: i128) -> Result<Rational> {
    if den == 0 {
        return Err(Error::State("rational with a zero denominator".into()));
    }
    let (mut n, mut d) = (num, den);
    if d < 0 {
        n = -n;
        d = -d;
    }
    let g = gcd_i128(n, d);
    n /= g;
    d /= g;
    let n = i64::try_from(n)
        .map_err(|_| Error::Shape("rational numerator does not fit in i64".into()))?;
    let d = i64::try_from(d)
        .map_err(|_| Error::Shape("rational denominator does not fit in i64".into()))?;
    Ok(Rational { num: n, den: d })
}

impl Rational {
    /// The rational `num / den`. A zero denominator is `Error::State`; the value is
    /// reduced and the sign moved to the numerator.
    pub fn new(num: i64, den: i64) -> Result<Rational> {
        from_i128(num as i128, den as i128)
    }

    /// An integer as a rational.
    pub fn from_int(n: i64) -> Rational {
        Rational { num: n, den: 1 }
    }

    /// The reduced numerator (the sign lives here).
    pub fn num(&self) -> i64 {
        self.num
    }

    /// The reduced denominator (always > 0).
    pub fn den(&self) -> i64 {
        self.den
    }

    /// True when the value is an integer (`den == 1`).
    pub fn is_integer(&self) -> bool {
        self.den == 1
    }

    /// The integer value, or `Error::Shape` when the value is not an integer.
    pub fn as_int(&self) -> Result<i64> {
        if self.den == 1 {
            Ok(self.num)
        } else {
            Err(Error::Shape(format!(
                "{} is not an integer",
                self.to_text()
            )))
        }
    }

    /// Exact addition.
    pub fn add(self, other: Rational) -> Result<Rational> {
        from_i128(
            self.num as i128 * other.den as i128 + other.num as i128 * self.den as i128,
            self.den as i128 * other.den as i128,
        )
    }

    /// Exact subtraction.
    pub fn sub(self, other: Rational) -> Result<Rational> {
        from_i128(
            self.num as i128 * other.den as i128 - other.num as i128 * self.den as i128,
            self.den as i128 * other.den as i128,
        )
    }

    /// Exact multiplication.
    pub fn mul(self, other: Rational) -> Result<Rational> {
        from_i128(
            self.num as i128 * other.num as i128,
            self.den as i128 * other.den as i128,
        )
    }

    /// Exact division; a zero divisor is `Error::State`.
    pub fn div(self, other: Rational) -> Result<Rational> {
        if other.num == 0 {
            return Err(Error::State("rational division by zero".into()));
        }
        from_i128(
            self.num as i128 * other.den as i128,
            self.den as i128 * other.num as i128,
        )
    }

    /// The stable text form: `3` for an integer, `3/2` otherwise (always reduced).
    pub fn to_text(&self) -> String {
        if self.den == 1 {
            format!("{}", self.num)
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
}
